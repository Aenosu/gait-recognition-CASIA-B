import torch
import torch.nn as nn
import torchvision.models.video as video_models

class GaitEmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        # Используем предобученную r3d_18 как основу или можно MobileNetV3 3D
        # В реальности нужно обучить свою, здесь загружаем случайные веса для демо
        self.backbone = video_models.r3d_18(pretrained=False)
        # Заменяем первый сверточный слой под 2 канала (полярности)
        self.backbone.stem[0] = nn.Conv3d(2, 64, kernel_size=(3, 7, 7), 
                                          stride=(1, 2, 2), padding=(1, 3, 3), bias=False)
        # Убираем классификатор
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.embedding = nn.Linear(num_features, embedding_dim)
        
    def forward(self, x):
        # x shape: (batch, 2, B, H, W)
        features = self.backbone(x)
        emb = self.embedding(features)
        return nn.functional.normalize(emb, p=2, dim=1)