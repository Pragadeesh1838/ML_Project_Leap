#!/usr/bin/env python3

import customtkinter as ctk
from password_predictor import PasswordPredictor
import threading
import time

class PasswordCheckerApp:
    def __init__(self):
        # Set appearance
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Initialize predictor
        try:
            self.predictor = PasswordPredictor()
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return
        
        # Create main window
        self.root = ctk.CTk()
        self.root.title("Password Strength Classifier - ML Powered")
        self.root.geometry("700x600")
        self.root.resizable(True, True)
        self.root.minsize(600, 500)
        
        # Center window
        self.center_window()
        
        # Create UI
        self.create_ui()
        
    def center_window(self):
        """Center window on screen"""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")
    
    def create_ui(self):
        """Create modern UI interface"""
        # Main container
        main_frame = ctk.CTkFrame(self.root, corner_radius=20)
        main_frame.pack(fill="both", expand=True, padx=25, pady=25)
        
        # Header
        header_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        header_frame.pack(fill="x", pady=(30, 20))
        
        title_label = ctk.CTkLabel(
            header_frame,
            text="Password Strength Classifier",
            font=ctk.CTkFont(size=36, weight="bold"),
            text_color="#FFFFFF"
        )
        title_label.pack()
        
        subtitle_label = ctk.CTkLabel(
            header_frame,
            text="AI-Powered Password Security Analysis",
            font=ctk.CTkFont(size=18),
            text_color="#B0B0B0"
        )
        subtitle_label.pack(pady=(5, 0))
        
        model_info = ctk.CTkLabel(
            header_frame,
            text=f"Model: {self.predictor.model_data['model_name']} | Accuracy: {self.predictor.model_data['cv_score']:.1%}",
            font=ctk.CTkFont(size=12),
            text_color="#808080"
        )
        model_info.pack(pady=(10, 0))
        
        # Input section
        input_frame = ctk.CTkFrame(main_frame, corner_radius=15)
        input_frame.pack(fill="x", pady=20, padx=30)
        
        input_label = ctk.CTkLabel(
            input_frame,
            text="Enter Password to Analyze:",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#FFFFFF"
        )
        input_label.pack(pady=(20, 10))
        
        # Password entry
        self.password_entry = ctk.CTkEntry(
            input_frame,
            placeholder_text="Type your password here...",
            font=ctk.CTkFont(size=16),
            height=45,
            corner_radius=10,
            border_width=2,
            show="*"
        )
        self.password_entry.pack(fill="x", padx=20, pady=(0, 15))
        
        # Controls frame
        controls_frame = ctk.CTkFrame(input_frame, fg_color="transparent")
        controls_frame.pack(fill="x", padx=20, pady=(0, 20))
        
        # Show password toggle
        self.show_password_var = ctk.BooleanVar()
        show_checkbox = ctk.CTkCheckBox(
            controls_frame,
            text="Show password",
            variable=self.show_password_var,
            command=self.toggle_password_visibility,
            font=ctk.CTkFont(size=14)
        )
        show_checkbox.pack(side="left")
        
        # Check button
        self.check_button = ctk.CTkButton(
            controls_frame,
            text="Check It",
            font=ctk.CTkFont(size=18, weight="bold"),
            height=45,
            width=150,
            corner_radius=25,
            command=self.check_password_threaded,
            hover_color="#1f538d"
        )
        self.check_button.pack(side="right")
        
        # Results section
        results_frame = ctk.CTkFrame(main_frame, corner_radius=15)
        results_frame.pack(fill="both", expand=True, pady=(0, 20), padx=30)
        
        results_label = ctk.CTkLabel(
            results_frame,
            text="Analysis Results:",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#FFFFFF"
        )
        results_label.pack(pady=(20, 10))
        
        # Main result
        self.result_label = ctk.CTkLabel(
            results_frame,
            text="Enter a password to see analysis",
            font=ctk.CTkFont(size=32, weight="bold"),
            text_color="#808080"
        )
        self.result_label.pack(pady=10)
        
        # Confidence
        self.confidence_label = ctk.CTkLabel(
            results_frame,
            text="",
            font=ctk.CTkFont(size=16),
            text_color="#B0B0B0"
        )
        self.confidence_label.pack()
        
        # Probabilities frame
        self.prob_frame = ctk.CTkFrame(results_frame, fg_color="transparent")
        self.prob_frame.pack(fill="x", padx=20, pady=10)
        
        # Recommendations
        self.recommendations_frame = ctk.CTkScrollableFrame(
            results_frame,
            height=100,
            corner_radius=10
        )
        self.recommendations_frame.pack(fill="x", padx=20, pady=(10, 20))
        
        # Loading indicator
        self.loading_label = ctk.CTkLabel(
            results_frame,
            text="",
            font=ctk.CTkFont(size=14),
            text_color="#4CAF50"
        )
        self.loading_label.pack()
        
        # Bind Enter key
        self.root.bind('<Return>', lambda event: self.check_password_threaded())
        self.password_entry.focus()
    
    def toggle_password_visibility(self):
        """Toggle password visibility"""
        if self.show_password_var.get():
            self.password_entry.configure(show="")
        else:
            self.password_entry.configure(show="*")
    
    def check_password_threaded(self):
        """Check password in separate thread"""
        password = self.password_entry.get().strip()
        
        if not password:
            self.show_result("Please enter a password", "#FF4444", "", {}, [])
            return
        
        # Show loading
        self.show_loading()
        
        # Run analysis in thread
        thread = threading.Thread(target=self.analyze_password, args=(password,))
        thread.daemon = True
        thread.start()
    
    def show_loading(self):
        """Show loading state"""
        self.result_label.configure(text="Analyzing...", text_color="#4CAF50")
        self.confidence_label.configure(text="")
        self.loading_label.configure(text="🔍 Running ML analysis...")
        self.check_button.configure(state="disabled", text="Analyzing...")
        
        # Clear previous results
        for widget in self.prob_frame.winfo_children():
            widget.destroy()
        for widget in self.recommendations_frame.winfo_children():
            widget.destroy()
    
    def analyze_password(self, password):
        """Analyze password using ML model"""
        try:
            # Add delay for better UX
            time.sleep(0.8)
            
            # Get comprehensive analysis
            analysis = self.predictor.analyze_password(password)
            
            # Update UI in main thread
            self.root.after(0, self.display_analysis, analysis)
            
        except Exception as e:
            error_msg = f"Analysis Error: {str(e)}"
            self.root.after(0, self.show_result, error_msg, "#FF4444", "", {}, [])
    
    def display_analysis(self, analysis):
        """Display comprehensive analysis results"""
        prediction = analysis['prediction']
        confidence = analysis['confidence']
        probabilities = analysis['probabilities']
        recommendations = analysis['recommendations']
        color = analysis['color']
        
        # Main result
        strength_text = str(prediction).upper()
        self.result_label.configure(text=strength_text, text_color=color)
        
        # Confidence
        confidence_text = f"Confidence: {confidence:.1%}"
        self.confidence_label.configure(text=confidence_text)
        
        # Class probabilities
        self.display_probabilities(probabilities)
        
        # Recommendations
        self.display_recommendations(recommendations)
        
        # Reset button
        self.loading_label.configure(text="")
        self.check_button.configure(state="normal", text="Check It")
    
    def display_probabilities(self, probabilities):
        """Display class probabilities as progress bars"""
        prob_title = ctk.CTkLabel(
            self.prob_frame,
            text="Class Probabilities:",
            font=ctk.CTkFont(size=14, weight="bold")
        )
        prob_title.pack(anchor="w", pady=(5, 10))
        
        colors = {"Weak": "#FF4444", "Medium": "#FFB84D", "Strong": "#4CAF50"}
        
        for class_name, prob in probabilities.items():
            # Class frame
            class_frame = ctk.CTkFrame(self.prob_frame, fg_color="transparent")
            class_frame.pack(fill="x", pady=2)
            
            # Class label
            class_label = ctk.CTkLabel(
                class_frame,
                text=f"{class_name}:",
                font=ctk.CTkFont(size=12),
                width=60
            )
            class_label.pack(side="left")
            
            # Progress bar
            progress = ctk.CTkProgressBar(
                class_frame,
                height=15,
                corner_radius=8,
                progress_color=colors.get(class_name, "#808080")
            )
            progress.pack(side="left", fill="x", expand=True, padx=(10, 10))
            progress.set(prob)
            
            # Percentage
            percent_label = ctk.CTkLabel(
                class_frame,
                text=f"{prob:.1%}",
                font=ctk.CTkFont(size=12),
                width=50
            )
            percent_label.pack(side="right")
    
    def display_recommendations(self, recommendations):
        """Display improvement recommendations"""
        if not recommendations:
            no_rec_label = ctk.CTkLabel(
                self.recommendations_frame,
                text="✅ No recommendations - Password looks good!",
                font=ctk.CTkFont(size=14),
                text_color="#4CAF50"
            )
            no_rec_label.pack(pady=10)
            return
        
        rec_title = ctk.CTkLabel(
            self.recommendations_frame,
            text="💡 Recommendations for Improvement:",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#FFB84D"
        )
        rec_title.pack(anchor="w", pady=(5, 10))
        
        for i, rec in enumerate(recommendations, 1):
            rec_label = ctk.CTkLabel(
                self.recommendations_frame,
                text=f"{i}. {rec}",
                font=ctk.CTkFont(size=12),
                text_color="#FFFFFF",
                anchor="w"
            )
            rec_label.pack(anchor="w", pady=2, padx=10)
    
    def show_result(self, text, color, confidence_text, probabilities, recommendations):
        """Show simple result (for errors)"""
        self.result_label.configure(text=text, text_color=color)
        self.confidence_label.configure(text=confidence_text)
        self.loading_label.configure(text="")
        self.check_button.configure(state="normal", text="Check It")
    
    def run(self):
        """Start the application"""
        try:
            self.root.mainloop()
        except AttributeError:
            pass

def main():
    app = PasswordCheckerApp()
    app.run()

if __name__ == "__main__":
    main()