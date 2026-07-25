# AI Calorie Tracker

Initial prototype for a calorie-tracking workflow that uses an OpenAI vision-capable model to inspect a food image and return a textual description.

At the moment, the project is exploratory. The current implementation loads a local image, converts it to Base64, sends it to the OpenAI API, and prints a response describing the food item and its likely ingredients or nutritional profile.

## Current Scope

- Load an OpenAI API key from a local `.env` file
- Open a sample food image from the `images/` folder
- Encode the image for a multimodal API request
- Send the image plus prompt to an OpenAI model
- Print the returned food description

This is not yet a full calorie tracker. The code currently identifies and describes food, but it does not calculate calories, persist meals, or expose a user interface.

## Project Structure

```text
ai-calorie-tracker/
|- images/
|  |- dish1.png
|  |- dish2.png
|  |- dish3.png
|  |- dish4.png
|  `- dish5.png
|- Build a Calorie Tracker.ipynb
|- main.py
|- pyproject.toml
|- uv.lock
`- README.md
```

## Requirements

- Python `3.14`
- An OpenAI API key

The project dependencies currently defined in `pyproject.toml` are:

- `openai`
- `pillow`
- `python-dotenv`
- `ipython`

## Setup

### Option 1: using `uv`

```bash
uv sync
```

### Option 2: using `pip`

```bash
python -m venv .venv
.venv\Scripts\activate
pip install openai pillow python-dotenv ipython
```

## Environment Configuration

Create a `.env` file in the project root with your API key:

```env
OPENAI_API_KEY=your_api_key_here
```

## How to Run

### Run the Python script

```bash
python main.py
```

Before running, update this line in [main.py](./main.py) if you want to analyze a different image:

```python
image_filename = "images/dish1.png"
```

### Run the notebook

Open [Build a Calorie Tracker.ipynb](./Build%20a%20Calorie%20Tracker.ipynb) in Jupyter and execute the cells step by step.

## What the Script Does

`main.py` currently follows this flow:

1. Loads environment variables with `python-dotenv`
2. Builds an `OpenAI` client from `OPENAI_API_KEY`
3. Opens a local image with Pillow
4. Converts the image into Base64
5. Sends a multimodal request to `gpt-5-nano`
6. Prints the model response

## Notes and Limitations

- The current prompt asks the model to identify and describe the food item.
- There is no structured calorie estimation yet.
- There is no database, API server, or frontend.
- The script currently prints part of the API key for validation. That is useful for local debugging, but it should be removed before any production use.
- The script uses IPython display helpers, so the notebook experience is more natural than plain terminal execution.

## Suggested Next Steps

- Return structured nutrition data instead of free text
- Estimate calories, macros, and serving size
- Accept arbitrary user-uploaded images
- Add response validation and error handling
- Separate reusable logic into modules
- Add tests for image encoding and API request handling
