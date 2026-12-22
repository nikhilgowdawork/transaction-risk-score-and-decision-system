import os
import textwrap
import joblib
import pandas as pd
import xgboost as xgb

from groq import Groq
from dotenv import load_dotenv


# ================================================================
# PATH CONFIGURATION
# ================================================================

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# backend/src
BACKEND_DIR = os.path.abspath(
    os.path.join(CURRENT_DIR, "..")
)

# project root
PROJECT_DIR = os.path.abspath(
    os.path.join(BACKEND_DIR, "..")
)

# .env is in project root
env_path = os.path.join(
    PROJECT_DIR,
    ".env"
)

load_dotenv(dotenv_path=env_path)


class LLMExplanationError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


# ================================================================
# FRAUD XAI EXPLAINER
# ================================================================

class FraudXAIExplainer:
    """
    Explainable AI (XAI) engine using SHAP
    to generate feature contributions for
    XGBoost model predictions.
    """

    def __init__(
        self,
        model_path: str = None
    ):
        # --------------------------------------------------------
        # If model path is not provided, use backend/models
        # --------------------------------------------------------

        if model_path is None:
            model_path = os.path.join(
                BACKEND_DIR,
                "models",
                "xgb_kmeans_smote.pkl"
            )

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at {model_path}."
            )

        print(
            f"Loading model for XAI from {model_path}..."
        )

        self.model = joblib.load(model_path)

    def explain_instance(
        self,
        instance_df: pd.DataFrame
    ):
        """
        Generates native XGBoost TreeSHAP values for one transaction.
        """

        booster = self.model.get_booster()
        contributions = booster.predict(
            xgb.DMatrix(instance_df, feature_names=list(instance_df.columns)),
            pred_contribs=True,
            iteration_range=(0, booster.num_boosted_rounds()),
        )
        return contributions

    def get_feature_contributions(
        self,
        instance_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Converts SHAP values into a readable DataFrame.
        """

        # Use XGBoost's native TreeSHAP implementation to avoid legacy
        # ntree_limit calls from older SHAP/XGBoost compatibility paths.
        vals = self.explain_instance(instance_df)[0][:-1]

        # Get feature names
        feature_names = instance_df.columns

        # Create readable table
        contributions = pd.DataFrame({
            "Feature": feature_names,
            "Feature_Value": instance_df.iloc[0].values,
            "SHAP_Contribution": vals
        })

        # Sort by absolute SHAP impact
        contributions = (
            contributions
            .sort_values(
                by="SHAP_Contribution",
                key=abs,
                ascending=False
            )
            .reset_index(drop=True)
        )

        return contributions


# ================================================================
# GROQ EXPLANATION
# ================================================================

    def generate_llm_explanation(self,
        risk_score: float,
        decision: str,
        input_df: pd.DataFrame,
        shap_df: pd.DataFrame = None
    ) -> str:

        """
        Uses Groq to convert mathematical SHAP
        explanations into a human-readable fraud audit.
        """

        api_key = os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise LLMExplanationError(
                "GROQ_API_KEY environment variable is not configured.",
                status_code=503,
            )

        # ------------------------------------------------------------
        # Extract transaction values
        # ------------------------------------------------------------

        amount = (
            float(input_df["amount"].iloc[0])
            if "amount" in input_df.columns
            else 0.0
        )

        old_orig = (
            float(input_df["oldbalanceOrg"].iloc[0])
            if "oldbalanceOrg" in input_df.columns
            else 0.0
        )

        new_orig = (
            float(input_df["newbalanceOrig"].iloc[0])
            if "newbalanceOrig" in input_df.columns
            else 0.0
        )

        old_dest = (
            float(input_df["oldbalanceDest"].iloc[0])
            if "oldbalanceDest" in input_df.columns
            else 0.0
        )

        new_dest = (
            float(input_df["newbalanceDest"].iloc[0])
            if "newbalanceDest" in input_df.columns
            else 0.0
        )

        # ------------------------------------------------------------
        # Convert SHAP contributions into text
        # ------------------------------------------------------------

        if shap_df is not None and not shap_df.empty:

            top_factors = []

            for _, row in shap_df.head(5).iterrows():

                if row["SHAP_Contribution"] > 0:
                    direction = (
                        "INCREASED risk (+fraud)"
                    )
                else:
                    direction = (
                        "DECREASED risk (-safe)"
                    )

                top_factors.append(
                    f"- Feature '{row['Feature']}' "
                    f"(Value: {row['Feature_Value']}) "
                    f"{direction} "
                    f"with a SHAP impact of "
                    f"{row['SHAP_Contribution']:+.4f}"
                )

            shap_text = "\n".join(
                top_factors
            )

        else:

            shap_text = (
                "No SHAP feature values supplied."
            )

        # ------------------------------------------------------------
        # Groq prompt
        # ------------------------------------------------------------

        prompt = textwrap.dedent(f"""
            You are a Senior AML & Financial Crime Analyst
            reviewing an automated fraud alert.

            Explain the operational reason why this transaction
            triggered a risk flag using the provided SHAP
            model explanations.

            TRANSACTION AUDIT TELEMETRY:

            - Amount Transferred: USD {amount:,.2f}
            - Sender Balance (Old -> New):
            USD {old_orig:,.2f} -> USD {new_orig:,.2f}

            - Receiver Balance (Old -> New):
            USD {old_dest:,.2f} -> USD {new_dest:,.2f}

            - Model Risk Score:
            {risk_score * 100:.2f}%

            - Engine Decision:
            {decision}

            MATHEMATICAL SHAP FEATURE ATTRIBUTIONS:

            {shap_text}

            RULES:

            1. Base the explanation explicitly on the
            top SHAP feature drivers.

            2. Do not use generic phrases such as
            "high model threshold".

            3. Explain why the transaction appears risky
            based on the transaction values and SHAP results.

            4. Format the output in concise Markdown.

            5. Do NOT use LaTeX math code.

            FORMAT:

            ### Executive Summary

            (2 direct sentences explaining the transaction
            anomaly and top SHAP drivers)

            ### Key Findings

            - **Primary Model Driver:**
            Describe the highest SHAP contribution feature
            and its business meaning.

            - **Sender/Receiver Dynamics:**
            Describe the account movement context.

        """)

        # ------------------------------------------------------------
        # Groq API call
        # ------------------------------------------------------------

        try:

            client = Groq(
                api_key=api_key,
                timeout=60.0,
            )

            response = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
            )

            choices = response.choices or []
            audit_text = (
                choices[0].message.content
                if choices and choices[0].message
                else None
            )
            if not audit_text or not audit_text.strip():
                finish_reasons = [
                    str(getattr(choice, "finish_reason", "unknown"))
                    for choice in choices
                ]
                reason = (
                    f" (finish reason: {', '.join(finish_reasons)})"
                    if finish_reasons
                    else ""
                )
                raise LLMExplanationError(
                    "Groq returned no audit text"
                    f"{reason}."
                )

            return audit_text.strip()

        except LLMExplanationError:
            raise
        except Exception as e:
            raise LLMExplanationError(
                f"Groq audit generation failed: {e}"
            ) from e


# ================================================================
# MAIN TEST
# ================================================================

if __name__ == "__main__":

    # ------------------------------------------------------------
    # Import pipeline
    # ------------------------------------------------------------

    from data_pipeline import PaySimDataPipeline

    # ------------------------------------------------------------
    # Original dataset path
    # ------------------------------------------------------------

    data_path = os.path.join(
        BACKEND_DIR,
        "data",
        "transactiondata.csv"
    )

    if not os.path.exists(data_path):

        data_path = os.path.join(
            BACKEND_DIR,
            "data",
            "paysim.csv"
        )

    # ------------------------------------------------------------
    # Create pipeline object
    # ------------------------------------------------------------

    pipeline = PaySimDataPipeline(
        raw_filepath=data_path,
        sample_size=200000
    )

    # ------------------------------------------------------------
    # IMPORTANT:
    #
    # Load already processed train/test files.
    #
    # This does NOT load the 6.3M-row original dataset.
    # ------------------------------------------------------------

    train_df, test_df = (
        pipeline.load_processed_data()
    )

    # ------------------------------------------------------------
    # Separate X and y
    # ------------------------------------------------------------

    X_test = test_df.drop(
        columns=["isFraud"]
    )

    y_test = test_df["isFraud"]

    # ------------------------------------------------------------
    # Load XAI model
    # ------------------------------------------------------------

    xai = FraudXAIExplainer()

    # ------------------------------------------------------------
    # Find fraud transactions
    # ------------------------------------------------------------

    fraud_indices = y_test[
        y_test == 1
    ].index

    if len(fraud_indices) == 0:

        print(
            "No fraud transactions found in test dataset."
        )

    else:

        # --------------------------------------------------------
        # Select first fraud transaction
        # --------------------------------------------------------

        fraud_index = fraud_indices[0]

        sample_fraud = X_test.loc[
            [fraud_index]
        ]

        # --------------------------------------------------------
        # 1. Compute SHAP values
        # --------------------------------------------------------

        contributions = (
            xai.get_feature_contributions(
                sample_fraud
            )
        )

        print(
            f"\n[XAI Interpretability Audit "
            f"- Transaction Index: {fraud_index}]"
        )

        print(
            contributions.to_string(
                index=False
            )
        )

        # --------------------------------------------------------
        # 2. Model prediction
        # --------------------------------------------------------

        risk_score = float(
            xai.model.predict_proba(
                sample_fraud
            )[0][1]
        )

        # --------------------------------------------------------
        # 3. Decision
        # --------------------------------------------------------

        if risk_score > 0.75:

            decision = (
                "BLOCK TRANSACTION"
            )

        else:

            decision = (
                "FLAG FOR REVIEW"
            )

        print(
            f"\nRisk Score: "
            f"{risk_score * 100:.2f}%"
        )

        print(
            f"Decision: {decision}"
        )

        # --------------------------------------------------------
        # 4. Groq explanation
        # --------------------------------------------------------

        try:
            audit_report = xai.generate_llm_explanation(
                risk_score=risk_score,
                decision=decision,
                input_df=sample_fraud,
                shap_df=contributions
            )
        except LLMExplanationError as e:
            audit_report = f"⚠️ LLM Audit Generation Error: {e}"

        print(
            "\n--- GEMINI AUDIT REPORT ---"
        )

        print(audit_report)