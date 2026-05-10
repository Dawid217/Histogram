import requests
from io import BytesIO

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3f/Fronalpstock_big.jpg/1280px-Fronalpstock_big.jpg"


def load_image_from_url(url):
    """
    Loads a remote image from a URL and converts it to RGB.
    Wikimedia Commons image links usually allow direct remote loading.
    """
    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content)).convert("RGB")
    return image


def get_luminance(rgb_array):
    """
    Calculates luminance from RGB channels.
    Formula uses common perceptual weights for red, green and blue.
    """
    red = rgb_array[:, :, 0].astype(float)
    green = rgb_array[:, :, 1].astype(float)
    blue = rgb_array[:, :, 2].astype(float)

    luminance = 0.299 * red + 0.587 * green + 0.114 * blue
    return luminance.astype(np.uint8)


def calculate_histograms(image):
    """
    Calculates histogram for luminance and for R, G, B channels.
    """
    rgb_array = np.array(image)
    luminance = get_luminance(rgb_array)

    hist_luma, _ = np.histogram(luminance, bins=256, range=(0, 255))
    hist_red, _ = np.histogram(rgb_array[:, :, 0], bins=256, range=(0, 255))
    hist_green, _ = np.histogram(rgb_array[:, :, 1], bins=256, range=(0, 255))
    hist_blue, _ = np.histogram(rgb_array[:, :, 2], bins=256, range=(0, 255))

    return rgb_array, luminance, hist_luma, hist_red, hist_green, hist_blue


def calculate_quality_values(rgb_array, luminance):
    """
    Calculates numeric values used for automatic technical quality assessment.
    """
    total_pixels = luminance.size

    mean_brightness = float(np.mean(luminance))
    contrast_std = float(np.std(luminance))

    p1 = float(np.percentile(luminance, 1))
    p99 = float(np.percentile(luminance, 99))
    tonal_range = p99 - p1

    shadow_clipping = float(np.sum(luminance <= 5) / total_pixels * 100)
    highlight_clipping = float(np.sum(luminance >= 250) / total_pixels * 100)

    dark_pixels = float(np.sum(luminance < 40) / total_pixels * 100)
    bright_pixels = float(np.sum(luminance > 215) / total_pixels * 100)

    red_mean = float(np.mean(rgb_array[:, :, 0]))
    green_mean = float(np.mean(rgb_array[:, :, 1]))
    blue_mean = float(np.mean(rgb_array[:, :, 2]))

    channel_difference = max(red_mean, green_mean, blue_mean) - min(red_mean, green_mean, blue_mean)

    return {
        "mean_brightness": mean_brightness,
        "contrast_std": contrast_std,
        "tonal_range_p1_p99": tonal_range,
        "shadow_clipping_percent": shadow_clipping,
        "highlight_clipping_percent": highlight_clipping,
        "dark_pixels_percent": dark_pixels,
        "bright_pixels_percent": bright_pixels,
        "red_mean": red_mean,
        "green_mean": green_mean,
        "blue_mean": blue_mean,
        "channel_difference": channel_difference
    }


def assess_image_quality(values):
    """
    Gives a simple automatic score based on histogram properties.
    This is a technical assessment, not an artistic assessment.
    """
    score = 100
    notes = []

    if values["mean_brightness"] < 70:
        score -= 20
        notes.append("Image may be underexposed.")

    if values["mean_brightness"] > 185:
        score -= 20
        notes.append("Image may be overexposed.")

    if values["shadow_clipping_percent"] > 1:
        penalty = min(25, values["shadow_clipping_percent"] * 4)
        score -= penalty
        notes.append("Shadow clipping detected. Some dark details may be lost.")

    if values["highlight_clipping_percent"] > 1:
        penalty = min(25, values["highlight_clipping_percent"] * 4)
        score -= penalty
        notes.append("Highlight clipping detected. Some bright details may be lost.")

    if values["contrast_std"] < 35:
        score -= 20
        notes.append("Low contrast detected.")

    if values["tonal_range_p1_p99"] < 120:
        score -= 15
        notes.append("Narrow tonal range detected.")

    if values["channel_difference"] > 35:
        score -= 10
        notes.append("Possible color cast detected.")

    score = int(max(0, min(100, round(score))))

    if score >= 80:
        grade = "Good technical quality"
    elif score >= 60:
        grade = "Average technical quality"
    else:
        grade = "Poor technical quality"

    if not notes:
        notes.append("No major exposure, contrast or color balance problems detected.")

    return score, grade, notes


def plot_results(image, hist_luma, hist_red, hist_green, hist_blue):
    """
    Displays the image and histograms.
    """
    levels = np.arange(256)

    plt.figure(figsize=(10, 5))
    plt.imshow(image)
    plt.axis("off")
    plt.title("Loaded remote image")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.bar(levels, hist_luma, width=1.0)
    plt.title("Luminance histogram")
    plt.xlabel("Brightness level 0-255")
    plt.ylabel("Pixel count")

    plt.subplot(2, 2, 2)
    plt.bar(levels, hist_red, width=1.0, color="red")
    plt.title("Red channel histogram")
    plt.xlabel("Value 0-255")
    plt.ylabel("Pixel count")

    plt.subplot(2, 2, 3)
    plt.bar(levels, hist_green, width=1.0, color="green")
    plt.title("Green channel histogram")
    plt.xlabel("Value 0-255")
    plt.ylabel("Pixel count")

    plt.subplot(2, 2, 4)
    plt.bar(levels, hist_blue, width=1.0, color="blue")
    plt.title("Blue channel histogram")
    plt.xlabel("Value 0-255")
    plt.ylabel("Pixel count")

    plt.tight_layout()
    plt.show()


def print_report(values, score, grade, notes):
    """
    Prints a short numerical report.
    """
    print("NUMERIC RESULTS")
    print("-" * 40)

    for key, value in values.items():
        print(f"{key}: {value:.2f}")

    print("\nAUTOMATIC TECHNICAL ASSESSMENT")
    print("-" * 40)
    print(f"Score: {score}/100")
    print(f"Grade: {grade}")

    print("\nNotes:")
    for note in notes:
        print(f"- {note}")


def main():
    image = load_image_from_url(IMAGE_URL)

    rgb_array, luminance, hist_luma, hist_red, hist_green, hist_blue = calculate_histograms(image)
    values = calculate_quality_values(rgb_array, luminance)
    score, grade, notes = assess_image_quality(values)

    plot_results(image, hist_luma, hist_red, hist_green, hist_blue)
    print_report(values, score, grade, notes)


if __name__ == "__main__":
    main()
