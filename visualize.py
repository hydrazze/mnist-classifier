import matplotlib.pyplot as plt
from pathlib import Path


def plot_history(history, best_epoch):
    Path("plots").mkdir(exist_ok=True)
    epochs = [record['epoch'] for record in history]
    train_losses = [record['train_loss'] for record in history]
    val_losses = [record['val_loss'] for record in history]
    val_accuracies = [record['val_accuracy'] * 100 for record in history]
    
    # График Loss
    plt.figure(figsize=(10,5))
    plt.plot(epochs, train_losses, label="train_loss")
    plt.plot(epochs, val_losses, label="val_loss")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title("Loss")
    plt.axvline(
            x=best_epoch,
            color='red',
            linestyle='--',
            label=f'Best epoch: {best_epoch}'
        )
    plt.grid(True)
    plt.legend()
    plt.savefig("plots/loss.png", dpi=150, bbox_inches="tight")
    plt.show()
    
    # График Accuracy
    plt.figure(figsize=(10,5))
    plt.plot(epochs, val_accuracies, label="val_accuracy")
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy')
    plt.axvline(
        x=best_epoch,
        color='red',
        linestyle='--',
        label=f'Best epoch: {best_epoch}'
    )
    plt.grid(True)
    plt.legend()
    plt.savefig("plots/accuracy.png", dpi=150, bbox_inches="tight")
    plt.show()