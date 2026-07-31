import flwr as fl
import tensorflow as tf
from model import build_model

# =========================
# CONFIG
# =========================
DATASET_PATH = "client1_data"   # 🔥 Change per client (client1_data, client2_data)

IMG_SIZE = 224
BATCH_SIZE = 32

# =========================
# DATA LOADING
# =========================
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# =========================
# LOAD MODEL
# =========================
model = build_model()

# =========================
# FEDERATED CLIENT
# =========================
class PlantClient(fl.client.NumPyClient):

    def get_parameters(self, config):
        print("\n📤 Sending parameters to server")
        return model.get_weights()

    def fit(self, parameters, config):
        print("\n🔁 Received global model")

        # Set global weights
        model.set_weights(parameters)

        print("⚙ Training locally...")
        history = model.fit(
            train_data,
            validation_data=val_data,
            epochs=1,
            verbose=1
        )

        # Extract metrics safely
        train_acc = float(history.history.get("accuracy", [0])[-1])
        train_loss = float(history.history.get("loss", [0])[-1])
        val_acc = float(history.history.get("val_accuracy", [0])[-1])
        val_loss = float(history.history.get("val_loss", [0])[-1])

        print(f"✅ Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        return (
            model.get_weights(),
            len(train_data),
            {
                "train_accuracy": train_acc,
                "train_loss": train_loss,
                "val_accuracy": val_acc,
                "val_loss": val_loss
            }
        )

    def evaluate(self, parameters, config):
        print("\n📥 Evaluating global model...")

        model.set_weights(parameters)

        try:
            loss, acc = model.evaluate(val_data, verbose=0)

            print(f"📊 Eval → Accuracy: {acc:.4f}, Loss: {loss:.4f}")

            return loss, len(val_data), {"accuracy": float(acc)}

        except Exception as e:
            print("❌ Evaluation failed:", e)

            # Return safe fallback (prevents server crash)
            return 0.0, 0, {"accuracy": 0.0}


# =========================
# START CLIENT
# =========================
print("🚀 Starting Federated Client...")

fl.client.start_numpy_client(
    server_address="10.138.35.242:8080",   # 🔥 Your ZeroTier Server IP
    client=PlantClient()
)