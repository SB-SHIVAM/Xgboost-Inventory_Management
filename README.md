<<<<<<< HEAD
# Shop stock assistant

Use Python 3.11 (tested with 3.11.18). The version noted in
`requirements.txt` is informational; pip does not install Python itself.

The synthetic dataset contains two CSV files:

- `data\restock_training.csv`: historical examples for training and evaluating
  the restock judge. Columns beginning with `label_` are targets, not inputs.
- `data\current_stock.csv`: the latest simulated stock snapshot, product details,
  and recent-sales aggregates used by the assistant's trained model.

The data is synthetic, not current information about your shop. The snapshot
is dated 2026-06-30; it is not automatically updated. The assistant does not
have monthly sales history or lost-sales summaries in this simplified layout.
Recent-sales aggregates remain necessary model inputs. The dataset generator
can recreate both CSV files:

```powershell
python generate_shop_dataset.py
```

Train the XGBoost restock judge using the single training CSV:

```powershell
python train_restock_judge.py
```

Training saves the model and time-ordered evaluation metrics as JSON in
`outputs_judge\`. The classifier predicts `OK`, `OVERSTOCK`, or `REORDER_NOW`.
Validate the model on real sales and stock data before using it for purchasing.

The desktop assistant requires the `shop-llm` Miniforge environment and a local
GGUF model. Start it with:

```powershell
conda activate shop-llm
python shop_assistant_gui.py --model-path "path\to\model.gguf"
```

The local model download was not completed; supply a GGUF file before starting.
The assistant uses the current stock snapshot and the saved judge model.
=======
# Xgboost-Inventory_Management
>>>>>>> 74f6a40dfd300b4bb79eaec62f74bc98c76c9dc4
