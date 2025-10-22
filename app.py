import cv2
import numpy as np
import os

def reduce_shadow(image_path):
    """
    Reduces shadows in an image using YUV color space and histogram equalization.
    """
    # Create output directory if it doesn't exist
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 1. Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image from {image_path}")
        return

    print("Image loaded successfully.")

    # 2. Convert from BGR (standard OpenCV) to YUV color space
    # Y = Luma (brightness)
    # U, V = Chroma (color)
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    print("Converted to YUV.")

    # 3. Split the channels
    y, u, v = cv2.split(img_yuv)

    # 4. Apply Histogram Equalization to the Y (brightness) channel
    # This redistributes the brightness values to make them more uniform,
    # which brightens dark (shadowed) areas.
    y_eq = cv2.equalizeHist(y)
    print("Applied histogram equalization to Y channel.")

    # 5. Merge the equalized Y channel back with the original U and V channels
    img_yuv_eq = cv2.merge([y_eq, u, v])

    # 6. Convert back from YUV to BGR
    img_output = cv2.cvtColor(img_yuv_eq, cv2.COLOR_YUV2BGR)
    print("Converted back to BGR.")

    # 7. Save the output image
    input_filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, f"result_{input_filename}")
    cv2.imwrite(output_path, img_output)

    print(f"Successfully processed image and saved result to {output_path}")

    # 8. (Optional) Display the images
    cv2.imshow('Original Image', img)
    cv2.imshow('Shadow Reduced Image', img_output)
    print("Press any key to close images...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- Main execution ---
if __name__ == "__main__":
    # Make sure you have an image in the 'images' folder
    image_file = os.path.join("images", "street.jpg.jpeg")
    
    if not os.path.exists(image_file):
        print(f"Error: Image not found at {image_file}")
        print("Please add a JPG image named 'street.jpg' to the 'images' folder.")
    else:
        reduce_shadow(image_file)