import os
import torch
import torch.nn as nn
import wandb
from evaluate import evaluate


def train(model, train_loader, test_loader, optimizer, device, epochs=100,
          scheduler=None, checkpoint_path='./checkpoints/best_mobilenetv2.pth',
          use_wandb=True):
    # CrossEntropy loss with label smoothing to avoid overfitting
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc = 0.0

    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    if checkpoint_path:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)

    print(f"\nTraining for {epochs} epochs on {device}...")
    # Main training loop for 100 epochs (default)
    for epoch in range(1, epochs + 1):
        # put model in train mode so dropout and BN work
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # reset previous gradients
            optimizer.zero_grad()
            # forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            # backpropagation and update weight logic
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

			#Ignore first val
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        # update learning rate using cosine scheduler
        if scheduler is not None:
            scheduler.step()

        train_acc = 100.0 * correct / max(total, 1)
        avg_train_loss = running_loss / len(train_loader)

        # Validation phase on test dataset
        # set to eval mode so dropout is off
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        # no gradients needed during testing
        with torch.no_grad():
            for v_images, v_labels in test_loader:
                v_images, v_labels = v_images.to(device), v_labels.to(device)
                v_outputs = model(v_images)
                val_loss_sum += criterion(v_outputs, v_labels).item()
                _, v_pred = v_outputs.max(1)
                val_total += v_labels.size(0)
                val_correct += v_pred.eq(v_labels).sum().item()

        val_loss = val_loss_sum / len(test_loader)
        test_acc = 100.0 * val_correct / max(val_total, 1)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(test_acc)

        # log epoch values to wandb
        if use_wandb and wandb.run is not None:
            wandb.log({
                "epoch": int(epoch),
                "train_loss": float(avg_train_loss),
                "val_loss": float(val_loss),
                "train_acc": float(train_acc),
                "val_acc": float(test_acc),
                "lr": float(optimizer.param_groups[0]['lr'])
            }, commit=True)

        # check if this is the best accuracy so far and save checkpoint
        is_best = test_acc > best_acc
        if is_best:
            best_acc = test_acc
            if checkpoint_path:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'best_acc': best_acc,
                    'optimizer_state_dict': optimizer.state_dict()
                }, checkpoint_path)

        best_mark = " [*BEST*]" if is_best else ""
        print(f"Epoch [{epoch:03d}/{epochs:03d}]  "
              f"Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%{best_mark}")

    print(f"\nTraining Complete. Best Test Acc: {best_acc:.2f}%")
    return history, best_acc
