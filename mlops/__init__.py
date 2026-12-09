"""MLflow MLOps layer for the care-management risk platform. See mlops/README.md."""
import os
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore", message=".*(Add type hints to the `predict` method|shap values output has changed"
                                          "|highly fragmented|eval_set.*deprecated).*")
