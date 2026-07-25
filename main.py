# ======================================================================================
# IMPORTS
# ======================================================================================

# Standard library imports
import base64
import io
import os

# Third-party imports
from dotenv import load_dotenv
from IPython.display import Markdown, display
from openai import OpenAI
from PIL import Image


# ======================================================================================
# OPENAI CLIENT CONFIGURATION
# ======================================================================================

# Load environment variables defined in the project's .env file.
load_dotenv()

# Retrieve the OpenAI API key from the environment variables.
openai_api_key = os.getenv("OPENAI_API_KEY")

# Initialize the OpenAI client using the retrieved API key.
openai_client = OpenAI(api_key=openai_api_key)

print("OpenAI client successfully configured.")

# Display only the first characters of the API key for configuration validation.
# WARNING:
# Even partial API keys should not normally be displayed in production environments.
print(openai_api_key[:15])


# ======================================================================================
# IMAGE LOADING AND PREVIEW
# ======================================================================================

# Path to the image that will be analyzed.
#
# The image must exist at the specified location. When working in a notebook,
# the path is usually relative to the directory where the notebook is running.
image_filename = "images/dish1.png"  # Change this to the desired image path.

# Load the image from disk using Pillow.
img = Image.open(image_filename)

# Display basic image metadata for validation and debugging.
print(f"Image '{image_filename}' loaded successfully.")
print(f"Format: {img.format}")
print(f"Size: {img.size}")
print(f"Mode: {img.mode}")

# Render the image directly in the Jupyter Notebook output.
display(img)

# Store the loaded image in a descriptive variable for later analysis.
image_to_analyze = img


# ======================================================================================
# IMAGE ENCODING
# ======================================================================================

def encode_image_to_base64(image_path_or_pil):
    """
    Convert an image into a Base64-encoded string.

    Base64 encoding transforms the binary content of an image into a text
    representation. This format is commonly used when sending image data
    inside JSON payloads or data URLs, such as those used by vision-capable
    OpenAI models.

    The function accepts two types of input:

    1. A file path represented as a string.
       The image is opened in binary mode and its raw bytes are encoded.

    2. A Pillow ``Image.Image`` object already loaded in memory.
       The image is first written to an in-memory byte buffer and then encoded.

    Args:
        image_path_or_pil:
            A string containing the path to an image file, or a Pillow
            ``Image.Image`` object containing an image already loaded
            into memory.

    Returns:
        str:
            A UTF-8 Base64 string representing the image contents.

    Raises:
        FileNotFoundError:
            If the provided string points to a file that does not exist.

        ValueError:
            If the input is neither a file path string nor a Pillow image.

    Notes:
        When a Pillow image does not contain format metadata, JPEG is used
        as the default format when writing the image to the memory buffer.
    """

    if isinstance(image_path_or_pil, str):
        # Validate that the provided image path exists before opening the file.
        if not os.path.exists(image_path_or_pil):
            raise FileNotFoundError(
                f"Image file not found at: {image_path_or_pil}"
            )

        # Read the image as binary data and convert it to Base64 text.
        with open(image_path_or_pil, "rb") as image_file:
            return base64.b64encode(
                image_file.read()
            ).decode("utf-8")

    elif isinstance(image_path_or_pil, Image.Image):
        # Create an in-memory binary buffer to avoid writing a temporary file.
        buffer = io.BytesIO()

        # Preserve the original image format whenever available.
        # JPEG is used as a fallback when the format is unknown.
        image_format = image_path_or_pil.format or "JPEG"

        # Save the image bytes into the memory buffer.
        image_path_or_pil.save(buffer, format=image_format)

        # Encode the buffered image data as a Base64 UTF-8 string.
        return base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

    else:
        raise ValueError(
            "Input must be a file path (str) or a PIL Image object."
        )


# ======================================================================================
# NOTEBOOK OUTPUT UTILITIES
# ======================================================================================

def print_markdown(text):
    """
    Render text as formatted Markdown in a Jupyter Notebook.

    This helper function converts the provided string into an IPython
    ``Markdown`` object and displays it in the notebook output cell.

    Args:
        text:
            The Markdown-compatible text that should be rendered.

    Returns:
        None:
            The function displays the formatted content directly and does
            not return a value.
    """

    display(Markdown(text))


# ======================================================================================
# OPENAI VISION REQUEST
# ======================================================================================

def query_openai_vision(
    client,
    image,
    prompt,
    model="gpt-5-nano"
):
    """
    Submit an image and a text prompt to an OpenAI vision-capable model.

    The function converts the provided image into Base64 format, constructs
    a multimodal chat message containing both text and image content, sends
    the request through the supplied OpenAI client, and returns the textual
    response generated by the model.

    Args:
        client:
            An initialized OpenAI client used to communicate with the API.

        image:
            A Pillow ``Image.Image`` object containing the image that should
            be analyzed.

        prompt:
            The textual instruction that explains what the model should
            identify, describe, or evaluate in the image.

        model:
            The OpenAI model used to process the request.
            Defaults to ``"gpt-5-nano"``.

    Returns:
        str:
            The textual content returned by the model.

            If an exception occurs during image encoding, request creation,
            API communication, or response processing, the function returns
            a string describing the error.

    Request structure:
        The generated message contains two content elements:

        - A text instruction containing the provided prompt.
        - An image URL containing the Base64-encoded image as a data URL.

    Notes:
        The function handles exceptions internally and returns an error
        message instead of propagating the exception to the notebook.
    """

    # Convert the Pillow image into a Base64 string suitable for the API payload.
    base64_image = encode_image_to_base64(image)

    try:
        # Build the multimodal message containing the prompt and image.
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:image/jpeg;base64,{base64_image}"
                            )
                        },
                    },
                ],
            }
        ]

        # Send the multimodal request to the selected OpenAI model.
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )

        # Extract and return the text generated by the model.
        return response.choices[0].message.content

    except Exception as e:
        # Return an understandable message when the API request fails.
        return f"Error calling API: {e}"


# ======================================================================================
# FOOD RECOGNITION PROMPT
# ======================================================================================

# Prompt that defines the context, task, input, and expected output format.
food_recognition_prompt = """
Context: I'm analyzing a food image for a calorie-tracking application.

Instruction: Please identify the food item in this image.

Input: [The image I'm about to share]

Output: Provide the name of the food, a brief description of what you see,
and, if possible, mention its typical ingredients or nutritional profile.
"""

# Display the complete prompt before sending it to the model.
print(food_recognition_prompt)


# ======================================================================================
# IMAGE ANALYSIS EXECUTION
# ======================================================================================

print("🤖 Querying OpenAI Vision...")

# Submit the loaded image and food recognition prompt to the OpenAI model.
openai_description = query_openai_vision(
    openai_client,
    image_to_analyze,
    food_recognition_prompt,
)

# Display the model's response in the notebook output.
print(openai_description)