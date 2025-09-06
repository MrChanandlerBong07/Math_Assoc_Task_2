def f():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import transforms
    import cv2
    import numpy as np

    # ------------------ DEFINE MODEL ------------------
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

    # ------------------ LOAD MODEL ------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP().to(device)
    model.load_state_dict(torch.load("mnist_mlp.pth", map_location=device))
    model.eval()

    # ------------------ PREPROCESSING FUNCTION ------------------
    def preprocess_image(path, dilation_strength=2):
        # Load image in grayscale
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        # Invert colors → digits white on black (like MNIST)
        img = cv2.bitwise_not(img)

        # Threshold to binary
        _, img = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)

        # ---- Thicken strokes (dilation) ----
        if dilation_strength > 0:
            kernel = np.ones((dilation_strength, dilation_strength), np.uint8)
            img = cv2.dilate(img, kernel, iterations=1)

        # Find bounding box and crop digit
        coords = cv2.findNonZero(img)
        x, y, w, h = cv2.boundingRect(coords)
        img = img[y:y+h, x:x+w]

        # Resize to 20x20 (keep aspect ratio)
        h, w = img.shape
        if h > w:
            new_h = 20
            new_w = int(w * (20.0 / h))
        else:
            new_w = 20
            new_h = int(h * (20.0 / w))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Pad to 28x28 (center digit)
        top = (28 - new_h) // 2
        bottom = 28 - new_h - top
        left = (28 - new_w) // 2
        right = 28 - new_w - left
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=0)

        # Normalize like MNIST
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(device)

        return img

    # ------------------ TEST WITH CUSTOM IMAGE ------------------
    img = preprocess_image("Training_Digit.png", dilation_strength=2)

    with torch.no_grad():
        output = model(img)
        _, predicted = torch.max(output, 1)
        print("Predicted digit:", predicted.item())
