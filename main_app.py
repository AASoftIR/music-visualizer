"""
Music Visual Converter - Main GUI Application
Converts music to visual video and back with beautiful animations
ALL DATA IS IN THE VIDEO - just load the video to get back exact audio!
"""

import customtkinter as ctk
from tkinter import filedialog, messagebox
import threading
import os
import numpy as np
from PIL import Image, ImageTk
import time


# Set appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class MusicVisualApp(ctk.CTk):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        
        # Window setup
        self.title("🎵 Music Visual Converter - Reversible Video")
        self.geometry("1400x900")
        self.minsize(1200, 800)
        
        # State
        self.encoded_data = None
        self.audio_path = None
        self.video_path = None
        self.playing = False
        
        # Initialize processors
        self._init_processors()
        
        # Build UI
        self._build_ui()
        
        # Bind events
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        
    def _init_processors(self):
        """Initialize audio and video processors"""
        from audio_processor import AudioProcessor, AudioVisualEncoder, AudioVisualDecoder
        from video_codec_steg import FastVideoExporter, VideoDecoder
        from visualizer import VisualizationEngine, VisualizationPlayer
        
        self.audio_processor = AudioProcessor()
        self.encoder = AudioVisualEncoder(self.audio_processor)
        self.decoder = AudioVisualDecoder(self.audio_processor)
        self.video_exporter = FastVideoExporter()
        self.video_decoder = VideoDecoder()
        
        self.engine = None
        self.player = None
        
    def _build_ui(self):
        """Build the user interface"""
        # Main container
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Left panel - Controls
        self._build_control_panel()
        
        # Right panel - Visualization
        self._build_visualization_panel()
        
        # Bottom panel - Timeline and playback
        self._build_playback_panel()
        
    def _build_control_panel(self):
        """Build left control panel"""
        self.control_frame = ctk.CTkFrame(self.main_frame, width=380)
        self.control_frame.pack(side="left", fill="y", padx=(0, 10))
        self.control_frame.pack_propagate(False)
        
        # Title
        title_label = ctk.CTkLabel(
            self.control_frame, 
            text="🎵 Music Visual Converter",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title_label.pack(pady=20)
        
        # Subtitle
        subtitle_label = ctk.CTkLabel(
            self.control_frame,
            text="Video ↔ Audio • Perfect Reversibility\nAll data embedded in the video!",
            font=ctk.CTkFont(size=12),
            text_color="gray"
        )
        subtitle_label.pack(pady=(0, 20))
        
        # === CREATE VIDEO Section ===
        create_frame = ctk.CTkFrame(self.control_frame)
        create_frame.pack(fill="x", padx=10, pady=5)
        
        create_label = ctk.CTkLabel(
            create_frame,
            text="🎬 CREATE: Audio → Video",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        create_label.pack(pady=10)
        
        create_desc = ctk.CTkLabel(
            create_frame,
            text="Creates a video with embedded audio data\nthat can be decoded back to exact audio",
            font=ctk.CTkFont(size=10),
            text_color="gray"
        )
        create_desc.pack(pady=(0, 5))
        
        self.load_audio_btn = ctk.CTkButton(
            create_frame,
            text="📁 Load Audio & Create Video",
            command=self._load_audio_and_export,
            height=45,
            fg_color="#2d5a27",
            hover_color="#3d7a37"
        )
        self.load_audio_btn.pack(fill="x", padx=10, pady=10)
        
        # === DECODE VIDEO Section ===
        decode_frame = ctk.CTkFrame(self.control_frame)
        decode_frame.pack(fill="x", padx=10, pady=5)
        
        decode_label = ctk.CTkLabel(
            decode_frame,
            text="🔊 DECODE: Video → Audio",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        decode_label.pack(pady=10)
        
        decode_desc = ctk.CTkLabel(
            decode_frame,
            text="Load a reversible video and\nextract the exact original audio",
            font=ctk.CTkFont(size=10),
            text_color="gray"
        )
        decode_desc.pack(pady=(0, 5))
        
        self.decode_video_btn = ctk.CTkButton(
            decode_frame,
            text="📂 Load Video & Extract Audio",
            command=self._decode_video,
            height=45,
            fg_color="#5a2d27",
            hover_color="#7a3d37"
        )
        self.decode_video_btn.pack(fill="x", padx=10, pady=10)
        
        # === PREVIEW Section ===
        preview_frame = ctk.CTkFrame(self.control_frame)
        preview_frame.pack(fill="x", padx=10, pady=5)
        
        preview_label = ctk.CTkLabel(
            preview_frame,
            text="👁️ PREVIEW",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        preview_label.pack(pady=10)
        
        self.preview_audio_btn = ctk.CTkButton(
            preview_frame,
            text="🎵 Preview Audio File",
            command=self._preview_audio,
            height=40
        )
        self.preview_audio_btn.pack(fill="x", padx=10, pady=5)
        
        # === SETTINGS Section ===
        settings_frame = ctk.CTkFrame(self.control_frame)
        settings_frame.pack(fill="x", padx=10, pady=5)
        
        settings_label = ctk.CTkLabel(
            settings_frame,
            text="⚙️ VISUAL SETTINGS",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        settings_label.pack(pady=10)
        
        # Color mode
        color_label = ctk.CTkLabel(settings_frame, text="Color Theme:")
        color_label.pack(pady=(5, 0))
        
        self.color_var = ctk.StringVar(value="rainbow")
        self.color_menu = ctk.CTkOptionMenu(
            settings_frame,
            variable=self.color_var,
            values=["rainbow", "fire", "ocean", "neon"],
            command=self._change_color_mode
        )
        self.color_menu.pack(fill="x", padx=10, pady=5)
        
        # Resolution
        res_label = ctk.CTkLabel(settings_frame, text="Video Resolution:")
        res_label.pack(pady=(10, 0))
        
        self.resolution_var = ctk.StringVar(value="1280x720")
        self.resolution_menu = ctk.CTkOptionMenu(
            settings_frame,
            variable=self.resolution_var,
            values=["1920x1080", "1280x720", "854x480"]
        )
        self.resolution_menu.pack(fill="x", padx=10, pady=5)
        
        # FPS
        fps_label = ctk.CTkLabel(settings_frame, text="Video FPS:")
        fps_label.pack(pady=(10, 0))
        
        self.fps_var = ctk.StringVar(value="24")
        self.fps_menu = ctk.CTkOptionMenu(
            settings_frame,
            variable=self.fps_var,
            values=["24", "30", "60"]
        )
        self.fps_menu.pack(fill="x", padx=10, pady=5)
        
        # === INFO Section ===
        self.info_frame = ctk.CTkFrame(self.control_frame)
        self.info_frame.pack(fill="x", padx=10, pady=5, side="bottom")
        
        self.info_label = ctk.CTkLabel(
            self.info_frame,
            text="Ready to convert!\n\nLoad an audio file to create\na reversible visualization video.",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        )
        self.info_label.pack(pady=10)
        
    def _build_visualization_panel(self):
        """Build right visualization panel"""
        self.viz_frame = ctk.CTkFrame(self.main_frame)
        self.viz_frame.pack(side="right", fill="both", expand=True)
        
        # Visualization canvas
        self.canvas_frame = ctk.CTkFrame(self.viz_frame)
        self.canvas_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Canvas label for displaying frames
        self.viz_label = ctk.CTkLabel(
            self.canvas_frame,
            text="🎵 Music Visual Converter\n\n"
                 "CREATE: Load audio → Get video with embedded data\n"
                 "DECODE: Load video → Get exact original audio\n\n"
                 "The video itself contains ALL the audio data!\n"
                 "No separate files needed for reconstruction.",
            font=ctk.CTkFont(size=14)
        )
        self.viz_label.pack(expand=True)
        
    def _build_playback_panel(self):
        """Build bottom playback panel"""
        self.playback_frame = ctk.CTkFrame(self.main_frame, height=100)
        self.playback_frame.pack(side="bottom", fill="x", pady=(10, 0))
        
        # Progress bar
        self.progress_frame = ctk.CTkFrame(self.playback_frame)
        self.progress_frame.pack(fill="x", padx=20, pady=10)
        
        self.time_label_start = ctk.CTkLabel(self.progress_frame, text="0:00")
        self.time_label_start.pack(side="left")
        
        self.progress_bar = ctk.CTkSlider(
            self.progress_frame,
            from_=0,
            to=1,
            command=self._seek
        )
        self.progress_bar.set(0)
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=10)
        
        self.time_label_end = ctk.CTkLabel(self.progress_frame, text="0:00")
        self.time_label_end.pack(side="right")
        
        # Playback controls
        self.controls_frame = ctk.CTkFrame(self.playback_frame)
        self.controls_frame.pack(pady=10)
        
        self.play_btn = ctk.CTkButton(
            self.controls_frame,
            text="▶️ Play",
            command=self._toggle_play,
            width=100,
            state="disabled"
        )
        self.play_btn.pack(side="left", padx=5)
        
        self.stop_btn = ctk.CTkButton(
            self.controls_frame,
            text="⏹️ Stop",
            command=self._stop,
            width=100,
            state="disabled"
        )
        self.stop_btn.pack(side="left", padx=5)
    
    def _load_audio_and_export(self):
        """Load audio file and export as reversible video"""
        # Select audio file
        audio_path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=[
                ("Audio Files", "*.mp3 *.wav *.flac *.ogg *.m4a"),
                ("MP3", "*.mp3"),
                ("WAV", "*.wav"),
                ("All Files", "*.*")
            ]
        )
        
        if not audio_path:
            return
        
        # Select output video path
        default_name = os.path.splitext(os.path.basename(audio_path))[0] + "_visual.avi"
        video_path = filedialog.asksaveasfilename(
            title="Save Reversible Video",
            defaultextension=".avi",
            initialfile=default_name,
            filetypes=[("AVI Video (Lossless)", "*.avi")]
        )
        
        if not video_path:
            return
        
        self.audio_path = audio_path
        self.video_path = video_path
        
        # Get settings
        resolution = self.resolution_var.get().split('x')
        width, height = int(resolution[0]), int(resolution[1])
        fps = int(self.fps_var.get())
        color_mode = self.color_var.get()
        
        # Create progress window
        self._show_progress_window("Creating Reversible Video", self._export_video_thread,
                                   audio_path, video_path, width, height, fps, color_mode)
    
    def _export_video_thread(self, progress_window, progress_bar, progress_label,
                             audio_path, video_path, width, height, fps, color_mode):
        """Export video in background thread"""
        try:
            # Encode audio
            self._update_progress(progress_label, progress_bar, 0.0, "Loading audio...")
            self.encoded_data = self.encoder.encode(audio_path)
            
            # Setup progress callback
            def update_progress(value, message):
                self.after(0, lambda: self._update_progress(progress_label, progress_bar, value, message))
            
            self.video_exporter.progress_callback = update_progress
            
            # Export video
            self.video_exporter.export_reversible_video(
                self.encoded_data,
                video_path,
                audio_path,
                width=width,
                height=height,
                fps=fps,
                color_mode=color_mode
            )
            
            # Success
            self.after(0, lambda: self._export_complete(progress_window, video_path))
            
        except Exception as e:
            error_msg = str(e)
            self.after(0, lambda err=error_msg: self._export_error(progress_window, err))
    
    def _decode_video(self):
        """Decode video and extract audio"""
        # Select video file
        video_path = filedialog.askopenfilename(
            title="Select Reversible Video",
            filetypes=[
                ("AVI Video (Lossless)", "*.avi"),
                ("All Video Files", "*.avi;*.mp4"),
                ("All Files", "*.*")
            ]
        )
        
        if not video_path:
            return
        
        # Select output audio path
        default_name = os.path.splitext(os.path.basename(video_path))[0] + "_extracted.wav"
        audio_path = filedialog.asksaveasfilename(
            title="Save Extracted Audio",
            defaultextension=".wav",
            initialfile=default_name,
            filetypes=[("WAV Audio", "*.wav")]
        )
        
        if not audio_path:
            return
        
        # Create progress window
        self._show_progress_window("Extracting Audio from Video", self._decode_video_thread,
                                   video_path, audio_path)
    
    def _decode_video_thread(self, progress_window, progress_bar, progress_label,
                             video_path, audio_path):
        """Decode video in background thread"""
        try:
            def update_progress(value, message):
                self.after(0, lambda: self._update_progress(progress_label, progress_bar, value, message))
            
            # Extract audio
            self.video_decoder.extract_and_save_audio(video_path, audio_path, update_progress)
            
            # Success
            self.after(0, lambda: self._decode_complete(progress_window, audio_path))
            
        except Exception as e:
            error_msg = str(e)
            self.after(0, lambda err=error_msg: self._decode_error(progress_window, err))
    
    def _preview_audio(self):
        """Preview audio file with visualization"""
        file_path = filedialog.askopenfilename(
            title="Select Audio File to Preview",
            filetypes=[
                ("Audio Files", "*.mp3 *.wav *.flac *.ogg"),
                ("All Files", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        self.info_label.configure(text="⏳ Loading preview...")
        self.update()
        
        try:
            # Encode audio
            self.encoded_data = self.encoder.encode(file_path)
            self.audio_path = file_path
            
            # Create visualization
            from visualizer import VisualizationEngine, VisualizationPlayer
            
            self.engine = VisualizationEngine(
                width=960, 
                height=540, 
                n_bars=64
            )
            self.engine.set_color_mode(self.color_var.get())
            
            self.player = VisualizationPlayer(self.encoded_data, self.engine)
            
            # Update UI
            duration = self.encoded_data['duration']
            self.time_label_end.configure(text=self._format_time(duration))
            
            self.info_label.configure(
                text=f"✅ Preview: {os.path.basename(file_path)}\n"
                     f"Duration: {self._format_time(duration)}\n"
                     f"Ready for playback"
            )
            
            # Enable playback
            self.play_btn.configure(state="normal")
            self.stop_btn.configure(state="normal")
            
            # Show first frame
            self._update_visualization()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load: {str(e)}")
            self.info_label.configure(text="❌ Failed to load")
    
    def _show_progress_window(self, title, thread_func, *args):
        """Show progress window and start background thread"""
        progress_window = ctk.CTkToplevel(self)
        progress_window.title(title)
        progress_window.geometry("450x180")
        progress_window.transient(self)
        progress_window.grab_set()
        
        # Center on parent
        progress_window.update_idletasks()
        x = self.winfo_x() + (self.winfo_width() - 450) // 2
        y = self.winfo_y() + (self.winfo_height() - 180) // 2
        progress_window.geometry(f"+{x}+{y}")
        
        progress_label = ctk.CTkLabel(progress_window, text="Starting...", font=ctk.CTkFont(size=12))
        progress_label.pack(pady=20)
        
        progress_bar = ctk.CTkProgressBar(progress_window, width=400)
        progress_bar.pack(pady=10)
        progress_bar.set(0)
        
        status_label = ctk.CTkLabel(progress_window, text="", font=ctk.CTkFont(size=10), text_color="gray")
        status_label.pack(pady=5)
        
        # Start thread
        thread = threading.Thread(
            target=thread_func,
            args=(progress_window, progress_bar, progress_label) + args,
            daemon=True
        )
        thread.start()
    
    def _update_progress(self, label, bar, value, message):
        """Update progress display"""
        bar.set(value)
        label.configure(text=f"{message} ({int(value * 100)}%)")
    
    def _export_complete(self, window, path):
        """Handle export completion"""
        window.destroy()
        messagebox.showinfo(
            "Success! 🎉",
            f"Reversible video created!\n\n"
            f"Saved to:\n{path}\n\n"
            f"✅ Audio data is HIDDEN in the video!\n"
            f"No extra files needed.\n\n"
            f"Use 'Load Video & Extract Audio' to get\n"
            f"the EXACT original audio back!"
        )
        self.info_label.configure(text=f"✅ Video created:\n{os.path.basename(path)}")
    
    def _export_error(self, window, error):
        """Handle export error"""
        window.destroy()
        messagebox.showerror("Error", f"Export failed:\n{error}")
        self.info_label.configure(text="❌ Export failed")
    
    def _decode_complete(self, window, path):
        """Handle decode completion"""
        window.destroy()
        messagebox.showinfo(
            "Success! 🎉",
            f"Audio extracted!\n\n"
            f"Saved to:\n{path}\n\n"
            f"The audio is an EXACT match of the original!"
        )
        self.info_label.configure(text=f"✅ Audio extracted:\n{os.path.basename(path)}")
    
    def _decode_error(self, window, error):
        """Handle decode error"""
        window.destroy()
        messagebox.showerror(
            "Error", 
            f"Failed to decode video:\n{error}\n\n"
            "Make sure this is a reversible video\n"
            "created by this application."
        )
        self.info_label.configure(text="❌ Decode failed")
    
    def _toggle_play(self):
        """Toggle playback"""
        if not self.player:
            return
        
        if self.playing:
            self.playing = False
            self.play_btn.configure(text="▶️ Play")
        else:
            self.playing = True
            self.play_btn.configure(text="⏸️ Pause")
            self._play_loop()
    
    def _play_loop(self):
        """Playback loop"""
        if not self.playing or not self.player:
            return
        
        # Update visualization
        self._update_visualization()
        
        # Advance frame
        self.player.next_frame()
        
        # Update progress
        progress = self.player.get_progress()
        self.progress_bar.set(progress)
        self.time_label_start.configure(
            text=self._format_time(self.player.get_current_time())
        )
        
        # Check if reached end
        if progress >= 1.0:
            self.playing = False
            self.play_btn.configure(text="▶️ Play")
            self.player.seek(0)
            self.progress_bar.set(0)
            return
        
        # Schedule next frame
        frame_delay = int(1000 / (self.encoded_data['sr'] / self.encoded_data['hop_length']))
        self.after(frame_delay, self._play_loop)
    
    def _stop(self):
        """Stop playback"""
        self.playing = False
        self.play_btn.configure(text="▶️ Play")
        if self.player:
            self.player.seek(0)
            self.progress_bar.set(0)
            self.time_label_start.configure(text="0:00")
            self._update_visualization()
    
    def _seek(self, value):
        """Seek to position"""
        if not self.player:
            return
        
        self.player.seek(value)
        self.time_label_start.configure(
            text=self._format_time(self.player.get_current_time())
        )
        self._update_visualization()
    
    def _update_visualization(self):
        """Update visualization display"""
        if not self.player:
            return
        
        # Get frame
        frame = self.player.get_current_frame()
        
        # Convert BGR to RGB
        frame_rgb = frame[:, :, ::-1]
        
        # Convert to PIL Image
        img = Image.fromarray(frame_rgb)
        
        # Resize to fit label
        canvas_width = self.canvas_frame.winfo_width() - 20
        canvas_height = self.canvas_frame.winfo_height() - 20
        
        if canvas_width > 100 and canvas_height > 100:
            img_ratio = img.width / img.height
            canvas_ratio = canvas_width / canvas_height
            
            if img_ratio > canvas_ratio:
                new_width = canvas_width
                new_height = int(canvas_width / img_ratio)
            else:
                new_height = canvas_height
                new_width = int(canvas_height * img_ratio)
            
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Convert to CTk image
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(img.width, img.height))
        
        # Update label
        self.viz_label.configure(image=ctk_img, text="")
        self.viz_label.image = ctk_img
    
    def _change_color_mode(self, mode):
        """Change visualization color mode"""
        if self.engine:
            self.engine.set_color_mode(mode)
            self._update_visualization()
    
    def _format_time(self, seconds: float) -> str:
        """Format time as M:SS"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"
    
    def _on_close(self):
        """Handle window close"""
        self.playing = False
        self.destroy()


def main():
    """Main entry point"""
    app = MusicVisualApp()
    app.mainloop()


if __name__ == "__main__":
    main()
