# Would You Have Survived the Titanic?

An interactive tool that predicts whether you'd have survived the Titanic, based on a feedforward neural network trained on the real Kaggle Titanic dataset. Enter a few details about yourself (or anyone) and get a live prediction.

**Try it live: [couldyousurvivethetitanic.streamlit.app](https://couldyousurvivethetitanic.streamlit.app/)**

## Where This Model Came From

This app doesn't train anything itself, it loads a neural network that was already trained, tuned, and evaluated in [Titanic-DTvsNN](https://github.com/WayneS0628/Titanic-DTvsNN), a full model-comparison project pitting a Decision Tree against a Neural Network on the same problem.

That project builds on an even earlier one, [titanic-eda](https://github.com/WayneS0628/titanic-eda), which explored the raw dataset and found that passenger class and sex were the dominant survival factors, that finding directly shaped which features the models here were trained on.

The full lineage:

1. **[titanic-eda](https://github.com/WayneS0628/titanic-eda)** — exploratory analysis, cleaning decisions, and the "who survived and why" investigation
2. **[Titanic-DTvsNN](https://github.com/WayneS0628/Titanic-DTvsNN)** — trains and tunes both a Decision Tree and a Neural Network, compares them head to head (NN won: 0.867 accuracy / 0.818 F1 vs the tree's 0.811 / 0.712), and submits predictions to Kaggle's official leaderboard (scored 0.7608)
3. **This repo** — takes the winning neural network from step 2 and wraps it in an interactive Streamlit app anyone can use

## The Model

- Feedforward neural network: `Dense(64, relu) → Dense(32, relu) → Dense(16, relu) → Dense(1, sigmoid)`
- Trained with SGD (learning rate 0.1), Binary Crossentropy loss, 200 epochs
- Features: **Sex, Fare, Family Size, Age, Passenger Class**
- Test set performance: 0.867 accuracy, 0.818 F1
- Kaggle public leaderboard score: 0.7608

Full training details, hyperparameter tuning, and the comparison against the decision tree baseline live in the [Titanic-DTvsNN](https://github.com/WayneS0628/Titanic-DTvsNN) repo.

## How It Works

The app doesn't retrain anything, it loads the model and scaler that were already saved from the training notebook (`saved_models/nn_model.keras` and `saved_models/scaler.pkl`), scales whatever inputs you provide the same way the training data was scaled, and runs a single forward pass to produce a survival probability.

```
Your inputs → scale with the fitted StandardScaler → feed into the trained NN → survival probability
```

## Running It Locally

Requires [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/WayneS0628/SurviveTheTitanic.git
cd SurviveTheTitanic
uv python pin 3.12
uv sync
uv run streamlit run app.py
```

Opens at `localhost:8501`.

## Tools

Python, Streamlit, TensorFlow/Keras, scikit-learn, pandas, uv. Hosted on Streamlit Community Cloud.

---

Part of my data science portfolio at [waynesimmonsjr.com](https://waynesimmonsjr.com)
