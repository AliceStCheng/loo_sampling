import os
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import shutil

# --- CONFIGURATION ---
# The folder containing the ORIGINAL CelebA data
SOURCE_ROOT = "data/celebA_v1.0"
SOURCE_IMG_DIR = os.path.join(SOURCE_ROOT, "img_align_celeba")

# The folder where we will save the RESIZED data
# We mimic the folder structure so WILDS still understands it
DEST_ROOT = "data_resized/celebA_v1.0" 
DEST_IMG_DIR = os.path.join(DEST_ROOT, "img_align_celeba")

TARGET_SIZE = (224, 224)
NUM_WORKERS = os.cpu_count()  # Uses all available cores

def resize_and_save(filename):
    """Worker function to resize a single image"""
    src_path = os.path.join(SOURCE_IMG_DIR, filename)
    dest_path = os.path.join(DEST_IMG_DIR, filename)
    
    try:
        if not os.path.exists(dest_path):
            with Image.open(src_path) as img:
                # Resize using Bilinear (fast & good quality)
                img = img.resize(TARGET_SIZE, Image.BILINEAR)
                img.save(dest_path, quality=95)
    except Exception as e:
        print(f"Error processing {filename}: {e}")

# def copy_metadata():
#     """Copies the .txt/.csv metadata files so the new folder works as a dataset"""
#     print("Copying metadata files...")
#     files = [f for f in os.listdir(SOURCE_ROOT) if os.path.isfile(os.path.join(SOURCE_ROOT, f))]
#     for f in files:
#         shutil.copy2(os.path.join(SOURCE_ROOT, f), os.path.join(DEST_ROOT, f))

def copy_metadata():
    """
    Copies metadata files. 
    CRITICAL: This ensures 'list_attr_celeba.txt' is transferred.
    Your custom dataset class needs this file to load 'Receding_Hairline' etc.
    """
    print("Copying metadata files...")
    
    # 1. Identify files in the source root
    if not os.path.exists(SOURCE_ROOT):
        print(f"Error: Source root {SOURCE_ROOT} does not exist.")
        return

    # Files to look for explicitly
    required_files = ['list_attr_celeba.txt', 'metadata.csv', 'list_eval_partition.txt']
    
    # Get all files in source
    source_files = [f for f in os.listdir(SOURCE_ROOT) if os.path.isfile(os.path.join(SOURCE_ROOT, f))]
    
    found_attr_file = False

    for fname in source_files:
        src = os.path.join(SOURCE_ROOT, fname)
        dst = os.path.join(DEST_ROOT, fname)
        shutil.copy2(src, dst)
        
        if fname == 'list_attr_celeba.txt':
            found_attr_file = True

    # 2. Validation Message
    if found_attr_file:
        print(f"SUCCESS: 'list_attr_celeba.txt' was found and copied.")
        print(f"You are ready to use custom confounders (Receding_Hairline, etc).")
    else:
        print(f"\n[WARNING] 'list_attr_celeba.txt' was NOT found in {SOURCE_ROOT}!")
        print("Your resizing is fine, but your Dataset class will fail to load custom attributes.")
        print("Please download 'list_attr_celeba.txt' manually and place it in:", DEST_ROOT)

def main():
    if not os.path.exists(SOURCE_IMG_DIR):
        print(f"Error: Could not find source images at {SOURCE_IMG_DIR}")
        return

    # Create destination directories
    os.makedirs(DEST_IMG_DIR, exist_ok=True)

    # Get list of images
    all_files = [f for f in os.listdir(SOURCE_IMG_DIR) if f.endswith(".jpg") or f.endswith(".png")]
    print(f"Found {len(all_files)} images. Resizing to {TARGET_SIZE}...")

    # Parallel processing
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        list(tqdm(executor.map(resize_and_save, all_files), total=len(all_files)))

    # Copy metadata so WILDS accepts this as a valid dataset
    copy_metadata()
    print("\nDone! New dataset located at:", os.path.abspath(DEST_ROOT))

if __name__ == '__main__':
    main()