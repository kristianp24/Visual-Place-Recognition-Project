import torch
from models.resnet import ResNetDescriptor

model = ResNetDescriptor(
    aggregation="salad",
    backbone_name="resnet18",
    pretrained=False,
    crop_layer="layer3",
    num_clusters=64,
    cluster_dim=128,
    token_dim=256,
    salad_dropout=0.3,
)

# Simulate two input images
images = torch.randn(2, 3, 224, 224)

# Forward pass
descriptors = model(images)

print("Input shape:", images.shape)
print("Output shape:", descriptors.shape)
print("Model output dimension:", model.output_dim)
print("Descriptor norms:", descriptors.norm(p=2, dim=1))

# Verify output
assert descriptors.shape == (2, 8448)
assert torch.isfinite(descriptors).all()

# Test backpropagation
loss = (descriptors[0] - descriptors[1]).square().sum()
loss.backward()

# Verify SALAD gradients
assert all(
    p.grad is not None and torch.isfinite(p.grad).all()
    for p in model.salad.parameters()
)

print("All integration tests passed.")