#  ------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
#  ------------------------------------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from typing import Optional, List

# LoRA 공통 동작을 담는 베이스 클래스입니다.
class LoRALayer():
    def __init__(
        self, 
        r: int, 
        lora_alpha: int, 
        lora_dropout: float,
        merge_weights: bool,
    ):
        # r: 저랭크 차원, 0이면 LoRA 비활성화입니다.
        self.r = r
        # lora_alpha: LoRA 업데이트의 스케일링에 쓰는 값입니다.
        self.lora_alpha = lora_alpha
        # lora_dropout: LoRA 경로에만 적용되는 드롭아웃입니다.
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # merged: 현재 LoRA 가중치가 base weight에 합쳐져 있는지 여부입니다.
        self.merged = False
        # merge_weights: eval()/train() 전환 시 가중치를 합칠지 여부입니다.
        self.merge_weights = merge_weights


# 임베딩 레이어에 LoRA를 붙이는 구현입니다.
class Embedding(nn.Embedding, LoRALayer):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        r: int = 0,
        lora_alpha: int = 1,
        merge_weights: bool = True,
        **kwargs
    ):
        # num_embeddings: 단어 사전 크기, embedding_dim: 임베딩 차원입니다.
        nn.Embedding.__init__(self, num_embeddings, embedding_dim, **kwargs)
        # dropout은 임베딩 경로에서는 사용하지 않고 0으로 둡니다.
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=0,
                           merge_weights=merge_weights)
        # 학습되는 LoRA 파라미터들입니다.
        if r > 0:
            # lora_A: (r, num_embeddings), 입력을 저랭크 공간으로 보냅니다.
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, num_embeddings)))
            # lora_B: (embedding_dim, r), 저랭크 공간을 다시 출력 차원으로 복원합니다.
            self.lora_B = nn.Parameter(self.weight.new_zeros((embedding_dim, r)))
            # scaling: 실제 LoRA 보정값의 크기를 조절합니다.
            self.scaling = self.lora_alpha / self.r
            # base embedding weight는 고정합니다.
            self.weight.requires_grad = False
        self.reset_parameters()

    # 임베딩 레이어 파라미터를 초기화합니다.
    def reset_parameters(self):
        nn.Embedding.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # lora_A는 0으로, lora_B는 정규분포로 초기화합니다.
            nn.init.zeros_(self.lora_A)
            nn.init.normal_(self.lora_B)

    # train/eval 전환 시 LoRA 가중치를 합치거나 분리합니다.
    def train(self, mode: bool = True):
        nn.Embedding.train(self, mode)
        if mode:
            if self.merge_weights and self.merged:
                # train 모드에서는 합쳐진 가중치를 다시 분리합니다.
                if self.r > 0:
                    self.weight.data -= (self.lora_B @ self.lora_A).transpose(0, 1) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                # eval 모드에서는 LoRA를 base weight에 합쳐 추론을 빠르게 합니다.
                if self.r > 0:
                    self.weight.data += (self.lora_B @ self.lora_A).transpose(0, 1) * self.scaling
                self.merged = True
        
    # 입력 토큰 x에 대해 LoRA 보정값을 더해 최종 임베딩을 계산합니다.
    def forward(self, x: torch.Tensor):
        if self.r > 0 and not self.merged:
            result = nn.Embedding.forward(self, x)
            after_A = F.embedding(
                x, self.lora_A.transpose(0, 1), self.padding_idx, self.max_norm,
                self.norm_type, self.scale_grad_by_freq, self.sparse
            )
            result += (after_A @ self.lora_B.transpose(0, 1)) * self.scaling
            return result
        else:
            return nn.Embedding.forward(self, x)
            

# 일반적인 선형층에 LoRA를 붙이는 구현입니다.
class Linear(nn.Linear, LoRALayer):
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False, # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = True,
        **kwargs
    ):
        # in_features: 입력 차원, out_features: 출력 차원입니다.
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        # LoRA 공통 속성을 초기화합니다.
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)

        # fan_in_fan_out: 가중치가 전치 형태로 저장되는 레이어인지 여부입니다.
        self.fan_in_fan_out = fan_in_fan_out
        # 학습되는 LoRA 파라미터들입니다.
        if r > 0:
            # lora_A: 입력 차원 -> 저랭크 차원
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            # lora_B: 저랭크 차원 -> 출력 차원
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            # scaling: LoRA 업데이트의 세기입니다.
            self.scaling = self.lora_alpha / self.r
            # base weight는 고정합니다.
            self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            # fan_in_fan_out 방식이면 weight를 전치해서 저장합니다.
            self.weight.data = self.weight.data.transpose(0, 1)

    # 선형층과 LoRA 파라미터를 초기화합니다.
    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # lora_A는 Kaiming 초기화, lora_B는 0으로 초기화합니다.
            # 논문과 초기값 순서가 약간 다르지만 성능에는 큰 영향이 없습니다.
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    # train/eval 전환 시 LoRA를 합치거나 분리합니다.
    def train(self, mode: bool = True):
        # weight 방향을 맞추기 위한 전치 함수입니다.
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if mode:
            if self.merge_weights and self.merged:
                # train 모드에서는 합쳐진 LoRA를 다시 분리합니다.
                if self.r > 0:
                    self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                # eval 모드에서는 LoRA를 base weight에 합칩니다.
                if self.r > 0:
                    self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = True       

    # 입력 x에 대해 base linear 결과와 LoRA 보정값을 합쳐 반환합니다.
    def forward(self, x: torch.Tensor):
        # weight 방향을 맞추기 위한 전치 함수입니다.
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.r > 0 and not self.merged:
            result = F.linear(x, T(self.weight), bias=self.bias)            
            result += (self.lora_dropout(x) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)


# QKV처럼 한 선형층 안에 여러 출력을 묶어둔 경우에 일부만 LoRA를 적용하는 구현입니다.
class MergedLinear(nn.Linear, LoRALayer):
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        lora_dropout: float = 0.,
        enable_lora: List[bool] = [False],
        fan_in_fan_out: bool = False,
        merge_weights: bool = True,
        **kwargs
    ):
        # 일반 선형층을 먼저 초기화합니다.
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        # LoRA 공통 속성을 초기화합니다.
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                           merge_weights=merge_weights)
        # enable_lora 길이로 out_features가 나누어 떨어져야 합니다.
        assert out_features % len(enable_lora) == 0, \
            'The length of enable_lora must divide out_features'
        # enable_lora: 어느 출력 블록에 LoRA를 적용할지 지정합니다.
        self.enable_lora = enable_lora
        # fan_in_fan_out: 가중치 저장 방향이 전치인지 여부입니다.
        self.fan_in_fan_out = fan_in_fan_out
        # 학습되는 LoRA 파라미터들입니다.
        if r > 0 and any(enable_lora):
            # lora_A: 활성화된 블록들에 대한 저랭크 입력 가중치입니다.
            self.lora_A = nn.Parameter(
                self.weight.new_zeros((r * sum(enable_lora), in_features)))
            # lora_B: 활성화된 블록들에 대한 저랭크 출력 가중치입니다.
            self.lora_B = nn.Parameter(
                self.weight.new_zeros((out_features // len(enable_lora) * sum(enable_lora), r))
            ) # weights for Conv1D with groups=sum(enable_lora)
            # scaling: LoRA 업데이트의 세기입니다.
            self.scaling = self.lora_alpha / self.r
            # base weight는 고정합니다.
            self.weight.requires_grad = False
            # lora_ind: 어떤 출력 위치에 LoRA를 넣을지 표시하는 마스크입니다.
            self.lora_ind = self.weight.new_zeros(
                (out_features, ), dtype=torch.bool
            ).view(len(enable_lora), -1)
            self.lora_ind[enable_lora, :] = True
            self.lora_ind = self.lora_ind.view(-1)
        self.reset_parameters()
        if fan_in_fan_out:
            # fan_in_fan_out이면 weight를 전치해서 저장합니다.
            self.weight.data = self.weight.data.transpose(0, 1)

    # 선형층과 LoRA 파라미터를 초기화합니다.
    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # lora_A는 Kaiming 초기화, lora_B는 0으로 초기화합니다.
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    # 활성화된 LoRA 블록 위치를 기준으로 빈 공간을 채웁니다.
    def zero_pad(self, x):
        result = x.new_zeros((len(self.lora_ind), *x.shape[1:]))
        result[self.lora_ind] = x
        return result

    # lora_A와 lora_B를 합쳐 실제 업데이트 행렬 delta_W를 만듭니다.
    def merge_AB(self):
        # weight 방향을 맞추기 위한 전치 함수입니다.
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        delta_w = F.conv1d(
            self.lora_A.unsqueeze(0), 
            self.lora_B.unsqueeze(-1), 
            groups=sum(self.enable_lora)
        ).squeeze(0)
        return T(self.zero_pad(delta_w))

    # train/eval 전환 시 LoRA를 합치거나 분리합니다.
    def train(self, mode: bool = True):
        # weight 방향을 맞추기 위한 전치 함수입니다.
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if mode:
            if self.merge_weights and self.merged:
                # train 모드에서는 합쳐진 LoRA를 다시 분리합니다.
                if self.r > 0 and any(self.enable_lora):
                    self.weight.data -= self.merge_AB() * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                # eval 모드에서는 LoRA를 base weight에 합칩니다.
                if self.r > 0 and any(self.enable_lora):
                    self.weight.data += self.merge_AB() * self.scaling
                self.merged = True        

    # 입력 x에 대해 base linear 결과와 LoRA 보정값을 합쳐 반환합니다.
    def forward(self, x: torch.Tensor):
        # weight 방향을 맞추기 위한 전치 함수입니다.
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.merged:
            return F.linear(x, T(self.weight), bias=self.bias)
        else:
            result = F.linear(x, T(self.weight), bias=self.bias)
            if self.r > 0:
                result += self.lora_dropout(x) @ T(self.merge_AB().T) * self.scaling
            return result

# Conv2d/Conv1d/Conv3d에 LoRA를 붙이기 위한 공통 구현입니다.
class ConvLoRA(nn.Module, LoRALayer):
    def __init__(self, conv_module, in_channels, out_channels, kernel_size, r=0, lora_alpha=1, lora_dropout=0., merge_weights=True, **kwargs):
        # conv_module: 실제 사용할 Conv 레이어 종류입니다.
        super(ConvLoRA, self).__init__()
        # conv: base convolution 레이어입니다.
        self.conv = conv_module(in_channels, out_channels, kernel_size, **kwargs)
        for name, param in self.conv.named_parameters():
            self.register_parameter(name, param)
        # LoRA 공통 속성을 초기화합니다.
        LoRALayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)
        # 이 구현은 kernel_size가 정수일 때를 전제로 합니다.
        assert isinstance(kernel_size, int)
        # 학습되는 LoRA 파라미터들입니다.
        if r > 0:
            # lora_A: 입력 채널/커널 기반의 저랭크 행렬입니다.
            self.lora_A = nn.Parameter(
                self.conv.weight.new_zeros((r * kernel_size, in_channels * kernel_size))
            )
            # lora_B: 출력 채널로 복원하는 저랭크 행렬입니다.
            self.lora_B = nn.Parameter(
              self.conv.weight.new_zeros((out_channels//self.conv.groups*kernel_size, r*kernel_size))
            )
            # scaling: LoRA 업데이트의 세기입니다.
            self.scaling = self.lora_alpha / self.r
            # base convolution weight는 고정합니다.
            self.conv.weight.requires_grad = False
        self.reset_parameters()
        # merged: 현재 LoRA 가중치가 합쳐져 있는지 여부입니다.
        self.merged = False

    # Conv 레이어와 LoRA 파라미터를 초기화합니다.
    def reset_parameters(self):
        self.conv.reset_parameters()
        if hasattr(self, 'lora_A'):
            # lora_A는 Kaiming 초기화, lora_B는 0으로 초기화합니다.
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    # train/eval 전환 시 LoRA를 합치거나 분리합니다.
    def train(self, mode=True):
        super(ConvLoRA, self).train(mode)
        if mode:
            if self.merge_weights and self.merged:
                if self.r > 0:
                    # train 모드에서는 합쳐진 LoRA를 다시 분리합니다.
                    self.conv.weight.data -= (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                if self.r > 0:
                    # eval 모드에서는 LoRA를 base weight에 합칩니다.
                    self.conv.weight.data += (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling
                self.merged = True

    # 입력 x에 대해 base convolution 결과와 LoRA 보정값을 합쳐 반환합니다.
    def forward(self, x):
        if self.r > 0 and not self.merged:
            return self.conv._conv_forward(
                x, 
                self.conv.weight + (self.lora_B @ self.lora_A).view(self.conv.weight.shape) * self.scaling,
                self.conv.bias
            )
        return self.conv(x)

# Conv2d 전용 LoRA 레이어입니다.
class Conv2d(ConvLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv2d, self).__init__(nn.Conv2d, *args, **kwargs)

# Conv1d 전용 LoRA 레이어입니다.
class Conv1d(ConvLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv1d, self).__init__(nn.Conv1d, *args, **kwargs)

# Can Extend to other ones like this

# Conv3d 전용 LoRA 레이어입니다.
class Conv3d(ConvLoRA):
    def __init__(self, *args, **kwargs):
        super(Conv3d, self).__init__(nn.Conv3d, *args, **kwargs)
