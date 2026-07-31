import flwr as fl
from model import build_model
import pandas as pd

# =========================
# LOAD MODEL
# =========================
model = build_model()

# =========================
# STORE RESULTS
# =========================
fl_history = {
    "round": [],
    "accuracy": [],
    "loss": []
}

# =========================
# METRIC AGGREGATION
# =========================
def weighted_average(metrics):
    """Weighted average of accuracy"""
    if not metrics:
        return {}

    accuracies = []
    examples = []

    for num_examples, m in metrics:
        if "accuracy" in m:
            accuracies.append(num_examples * m["accuracy"])
            examples.append(num_examples)

    if not examples:
        return {}

    return {"accuracy": sum(accuracies) / sum(examples)}

# =========================
# CUSTOM STRATEGY
# =========================
class SaveModelStrategy(fl.server.strategy.FedAvg):

    def aggregate_fit(self, server_round, results, failures):
        # 🔥 Handle no client results
        if not results:
            print("⚠️ No results received from clients")
            return None

        aggregated = super().aggregate_fit(server_round, results, failures)

        if aggregated is not None:
            print("\n💾 Saving Global Federated Model...")

            try:
                weights = fl.common.parameters_to_ndarrays(aggregated[0])
                model.set_weights(weights)

                # 🔥 Use modern format
                model.save("federated_global_model.keras")

                print("✅ Global model saved successfully")

            except Exception as e:
                print("❌ Error saving model:", e)

        return aggregated

    def aggregate_evaluate(self, rnd, results, failures):
        # 🔥 Handle evaluation failures safely
        if not results:
            print("⚠️ No evaluation results received from clients")
            return None

        aggregated = super().aggregate_evaluate(rnd, results, failures)

        if aggregated is not None:
            loss, metrics = aggregated

            # Safe extraction
            acc = metrics.get("accuracy", None)

            if acc is not None:
                fl_history["round"].append(rnd)
                fl_history["accuracy"].append(acc)
                fl_history["loss"].append(loss)

                # Save results
                pd.DataFrame(fl_history).to_csv("fl_results.csv", index=False)

                print(f"🌍 Round {rnd}: Accuracy={acc:.4f}, Loss={loss:.4f}")
            else:
                print(f"⚠️ Round {rnd}: Accuracy not available")

        return aggregated

# =========================
# STRATEGY CONFIG
# =========================
strategy = SaveModelStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=2,
    min_evaluate_clients=2,
    min_available_clients=2,
    evaluate_metrics_aggregation_fn=weighted_average,
)

print("🚀 Federated Server Started on port 8080")

# =========================
# START SERVER
# =========================
fl.server.start_server(
    server_address="0.0.0.0:8080",
    config=fl.server.ServerConfig(num_rounds=5),
    strategy=strategy
)