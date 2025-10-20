import os
import moviepy.video.io.ImageSequenceClip
import re


def record_png_to_mp4(image_folder, fps=5, early_stop=False):
    # Helper function for natural sorting (optional, use if filenames have numbers)
    def natural_sort_key(s):
        return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

    image_files = sorted([os.path.join(image_folder, img)
                          for img in os.listdir(image_folder)
                          if img.endswith(".png")], key=natural_sort_key)

    if early_stop:
        selected_images = []
        # Add images to the list until the special image is encountered
        for img in image_files:
            selected_images.append(img)
            if os.path.basename(img) == 'image_episode_26_step_55.png':
                break
        image_files = selected_images
        print(image_files)

    clip = moviepy.video.io.ImageSequenceClip.ImageSequenceClip(image_files, fps=fps)
    output_file = os.path.join(image_folder, 'experience_video.mp4')
    # clip.write_videofile(os.path.join(image_folder, 'experience_video2.mp4'), codec='h264')
    clip.write_videofile(
        filename=output_file,
        codec='libx264',  # Specify codec
        fps=fps,  # Set frames per second
        preset='medium',  # Encoding preset (optional)
        ffmpeg_params=['-pix_fmt', 'yuv420p', '-b:v', '8000k']  # Pixel format and bitrate for compatibility
    )


if __name__ == "__main__":
    exp_folder = (
        '../wandb_models_logs/MiniGrid-RedBlueDoors-6x6-v0/run-20241119_095629-rhmycjgs-woven-violet-2/experiences/experience-20241120_074623-ep_50-mode_optimal_2')
    record_png_to_mp4(exp_folder, fps=4, early_stop=False)
