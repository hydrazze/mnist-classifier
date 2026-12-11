import torch
import matplotlib.pyplot as plt
from model import MLP

def load_model():
    model = MLP()
    state_dict = torch.load("checkpoints/best_model.pt", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    
    return model

def predict(model, x):
    with torch.no_grad():
        logits = model(x)
        predictions = torch.softmax(logits, dim=1)
        predicted_class = predictions.argmax(dim=1).item()
        confidence = predictions[0, predicted_class].item()

    return predicted_class, confidence

if __name__ == "__main__":
    from data import load_data

    _, _, _, _, X_test, y_test = load_data()

    model = load_model()

    index = 0
    x = X_test[index].reshape(1, 784)

    predicted_class, confidence = predict(model, x)

    print(f"True class: {y_test[index].item()}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")

    plt.imshow(x.reshape(28, 28), cmap="gray")
    plt.axis("off")
    plt.show()