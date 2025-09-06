import tarfile
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

Loss = []
Epochslist = []

# ------------------ UNPACK MNIST ------------------
file = "mnist_png.tar.gz"  # path to your downloaded file
with tarfile.open(file, "r:gz") as tar:
    tar.extractall("mnist_png", filter="data")  # safer extraction

# ------------------ DATA PREP ------------------
transform = transforms.Compose([
    transforms.Grayscale(),  
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.ImageFolder("mnist_png/training", transform=transform)
test_dataset = datasets.ImageFolder("mnist_png/testing", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# ------------------ MLP MODEL ------------------
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(28*28, 128)  
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)      

    def forward(self, x):
        x = x.view(-1, 28*28)   # flatten
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ------------------ TRAINING ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 12
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    Loss.append(total_loss / len(train_loader))
    Epochslist.append(epoch + 1)

# ------------------ EVALUATION ------------------
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Accuracy: {100 * correct / total:.2f}%")

# ------------------ GRAPH PRINTING ------------------
print("Graph of Losses : ")
plt.bar(Epochslist, Loss, color='skyblue')
plt.title("Loss per Epoch")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()

# ------------------ SAVE MODEL ------------------
torch.save(model.state_dict(), "mnist_mlp.pth")
print("Model Saved as mnist_mlp.pth. To Run Testing type Test :")
x = input()
if x.lower() == "test":
    from Model_Testing import f
    f()
print("Type c if correct , w if wrong")
x=input()
if x.lower()=="c":
    print("Lessgo GNG "+chr(10084))
elif x.lower()=="w":
    print("Sowwy GNG "+chr(129402))
else:
    print("Dumbo Can't Even type correctly")
