import asyncio
from pipecat.frames.frames import EndFrame, LLMMessagesFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_response import LLMAssistantResponseAggregator, LLMUserResponseAggregator
from pipecat.transports.services.daily import DailyParams, DailyTransport
from pipecat.services.openai import OpenAILLMService
from pipecat.audio.vad.silero import SileroVADAnalyzer
import cv2
import numpy as np
from daily import Daily, CallClient, EventHandler
from datetime import datetime
import os
import json

class BehaviorAnalyzer:
    """Advanced human behavior analysis on video frames"""
    def __init__(self):
        # Load Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Tracking variables
        self.frame_count = 0
        self.total_faces_detected = 0
        self.gaze_away_count = 0
        self.analysis_results = []
    
    def analyze_frame(self, frame):
        """Analyze a single frame for behavior indicators"""
        self.frame_count += 1
        
        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        num_faces = len(faces)
        self.total_faces_detected += num_faces
        
        # Analyze each face
        eye_contact = False
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Detect eyes within face region
            roi_gray = gray[y:y+h, x:x+w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray)
            
            # Check for eye contact (both eyes visible)
            if len(eyes) >= 2:
                eye_contact = True
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (255, 0, 0), 2)
            else:
                self.gaze_away_count += 1
        
        # Calculate engagement metrics
        engagement_score = min(num_faces / 1.0, 1.0)  # Normalize 0-1
        
        analysis = {
            "frame_number": self.frame_count,
            "timestamp": datetime.now().isoformat(),
            "faces_detected": num_faces,
            "eye_contact": eye_contact,
            "engagement_score": engagement_score,
            "potential_deception_indicators": {
                "no_eye_contact": not eye_contact,
                "multiple_people": num_faces > 1,
                "no_face_detected": num_faces == 0
            }
        }
        
        self.analysis_results.append(analysis)
        
        # Display analysis on frame
        cv2.putText(frame, f"Faces: {num_faces}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Eye Contact: {eye_contact}", (10, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Engagement: {engagement_score:.2f}", (10, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return analysis, frame
    
    def get_summary_report(self):
        """Generate a summary report of all analyzed frames"""
        if self.frame_count == 0:
            return {"error": "No frames analyzed"}
        
        avg_engagement = sum(r["engagement_score"] for r in self.analysis_results) / len(self.analysis_results)
        eye_contact_percentage = sum(1 for r in self.analysis_results if r["eye_contact"]) / len(self.analysis_results) * 100
        
        return {
            "total_frames_analyzed": self.frame_count,
            "average_engagement_score": avg_engagement,
            "eye_contact_percentage": eye_contact_percentage,
            "gaze_away_count": self.gaze_away_count,
            "deception_risk_score": self._calculate_deception_risk(),
            "detailed_results": self.analysis_results
        }
    
    def _calculate_deception_risk(self):
        """Calculate overall deception risk based on behavior patterns"""
        if not self.analysis_results:
            return 0.0
        
        risk_factors = 0
        total_checks = 0
        
        for result in self.analysis_results:
            indicators = result["potential_deception_indicators"]
            risk_factors += sum(indicators.values())
            total_checks += len(indicators)
        
        return (risk_factors / total_checks) * 100 if total_checks > 0 else 0.0


class MyEventHandler(EventHandler):
    """Event handler for Daily.co video streams"""
    def __init__(self, analyzer):
        super().__init__()
        self.analyzer = analyzer
        self.video_sub = None
        
    def on_new_participant_track(self, ev):
        """Handle incoming video streams for analysis"""
        if ev.track.kind == "video" and not self.video_sub:
            self.video_sub = ev.track.subscribe(self.on_video_frame)
    
    def on_video_frame(self, frame):
        """Process video frame for behavior analysis from Daily.co stream"""
        img = frame.to_ndarray(format="bgr24")
        analysis, annotated_frame = self.analyzer.analyze_frame(img)
        print(f"Behavior analysis: {analysis}")


# ============================================================================
# LOCAL VIDEO TESTING FUNCTIONS (for temporary testing)
# ============================================================================

async def process_local_video(video_path, output_dir="output"):
    """Process a local video file for behavior analysis (TESTING MODE)"""
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return
    
    # Initialize video capture
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n{'='*60}")
    print(f"Processing Video: {os.path.basename(video_path)}")
    print(f"{'='*60}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Total Frames: {total_frames}")
    print(f"Duration: {total_frames/fps:.2f} seconds")
    print(f"{'='*60}\n")
    
    # Initialize behavior analyzer
    analyzer = BehaviorAnalyzer()
    
    # Setup output video writer
    output_video_path = os.path.join(output_dir, f"analyzed_{os.path.basename(video_path)}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    frame_skip = 1  # Process every frame (set to higher value to skip frames)
    frame_number = 0
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_number += 1
            
            # Process every nth frame
            if frame_number % frame_skip == 0:
                # Analyze frame
                analysis, annotated_frame = analyzer.analyze_frame(frame)
                
                # Write annotated frame to output video
                out.write(annotated_frame)
                
                # Display progress
                if frame_number % (fps * 5) == 0:  # Every 5 seconds
                    print(f"Processed {frame_number}/{total_frames} frames "
                          f"({frame_number/total_frames*100:.1f}%)")
                
                # Optional: Display frame (comment out for headless processing)
                cv2.imshow('Behavior Analysis - LOCAL TEST MODE', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\nProcessing interrupted by user")
                    break
            
            # Small async yield to prevent blocking
            if frame_number % 30 == 0:
                await asyncio.sleep(0.01)
    
    finally:
        # Cleanup
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Generate and save report
        report = analyzer.get_summary_report()
        report_path = os.path.join(output_dir, f"analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n{'='*60}")
        print("ANALYSIS COMPLETE")
        print(f"{'='*60}")
        print(f"Annotated video saved to: {output_video_path}")
        print(f"Analysis report saved to: {report_path}")
        print(f"\nSUMMARY:")
        print(f"  Total Frames Analyzed: {report['total_frames_analyzed']}")
        print(f"  Average Engagement Score: {report['average_engagement_score']:.2f}")
        print(f"  Eye Contact Percentage: {report['eye_contact_percentage']:.1f}%")
        print(f"  Deception Risk Score: {report['deception_risk_score']:.1f}%")
        print(f"{'='*60}\n")


async def process_webcam(duration_seconds=60):
    """Process live webcam feed for testing (TESTING MODE)"""
    
    print(f"\n{'='*60}")
    print("Starting Webcam Analysis - LOCAL TEST MODE")
    print(f"{'='*60}")
    print(f"Duration: {duration_seconds} seconds")
    print("Press 'q' to stop early")
    print(f"{'='*60}\n")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Initialize behavior analyzer
    analyzer = BehaviorAnalyzer()
    
    start_time = datetime.now()
    
    try:
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to capture frame")
                break
            
            # Analyze frame
            analysis, annotated_frame = analyzer.analyze_frame(frame)
            
            # Display frame
            cv2.imshow('Webcam Behavior Analysis - LOCAL TEST MODE', annotated_frame)
            
            # Check for exit conditions
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\nAnalysis stopped by user")
                break
            
            elapsed = (datetime.now() - start_time).total_seconds()
            if elapsed >= duration_seconds:
                print(f"\nAnalysis complete after {duration_seconds} seconds")
                break
            
            await asyncio.sleep(0.01)
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        report = analyzer.get_summary_report()
        print(f"\n{'='*60}")
        print("WEBCAM ANALYSIS SUMMARY")
        print(f"{'='*60}")
        print(f"Total Frames Analyzed: {report['total_frames_analyzed']}")
        print(f"Average Engagement Score: {report['average_engagement_score']:.2f}")
        print(f"Eye Contact Percentage: {report['eye_contact_percentage']:.1f}%")
        print(f"Deception Risk Score: {report['deception_risk_score']:.1f}%")
        print(f"{'='*60}\n")


# ============================================================================
# DAILY.CO LIVE STREAMING FUNCTIONS (for production use)
# ============================================================================

async def run_daily_analysis(room_url, openai_api_key):
    """Run behavior analysis on Daily.co live video call (PRODUCTION MODE)"""
    
    # Initialize Daily context
    daily = Daily.init()
    
    # Create behavior analyzer
    analyzer = BehaviorAnalyzer()
    event_handler = MyEventHandler(analyzer)
    
    # Create call client
    client = daily.create_call_client(event_handler)
    
    # Join Daily room as AI bot
    await client.join(room_url)
    
    print("AI bot joined video call. Analyzing human behavior...")
    
    # Pipecat pipeline for voice AI + stream processing
    transport = DailyTransport(
        room_url,
        None,
        "Behavior Analysis Bot",
        DailyParams(audio_out_enabled=True, camera_out_enabled=False)
    )
    
    llm = OpenAILLMService(api_key=openai_api_key, model="gpt-4o-mini")
    
    pipeline = Pipeline([
        transport.input(),
        SileroVADAnalyzer(),
        LLMUserResponseAggregator(),
        llm,
        LLMAssistantResponseAggregator(),
        transport.output(),
    ])
    
    async with pipeline.run() as pipe:
        # Send initial message
        await pipe.push(LLMMessagesFrame([{
            "role": "system", 
            "content": "You are a behavior analyst in a video call with an insurance claimant. Analyze their responses and behavior patterns."
        }]))
        
        # Keep processing until manually stopped
        while True:
            await asyncio.sleep(1)


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

async def main():
    """Main entry point - choose between local testing or Daily.co production mode"""
    
    print("\n" + "="*60)
    print("CLAIMANT BEHAVIOR ANALYSIS SYSTEM")
    print("="*60)
    print("\nSelect mode:")
    print("1. LOCAL TEST: Process video file")
    print("2. LOCAL TEST: Process webcam (live)")
    print("3. PRODUCTION: Daily.co live video call analysis")
    print("="*60)
    
    mode = input("\nEnter mode (1, 2, or 3): ").strip()
    
    if mode == "1":
        # LOCAL TEST MODE: Process a video file
        video_path = input("Enter video file path: ").strip()
        
        # Remove quotes if present
        video_path = video_path.strip('"').strip("'")
        
        await process_local_video(video_path)
        
    elif mode == "2":
        # LOCAL TEST MODE: Process webcam
        duration = input("Enter duration in seconds (default 60): ").strip()
        duration = int(duration) if duration else 60
        
        await process_webcam(duration_seconds=duration)
        
    elif mode == "3":
        # PRODUCTION MODE: Daily.co live streaming
        print("\n" + "="*60)
        print("DAILY.CO PRODUCTION MODE")
        print("="*60)
        
        room_url = input("Enter Daily.co room URL: ").strip()
        if not room_url:
            room_url = "https://your-domain.daily.co/your-analysis-room"
            print(f"Using default: {room_url}")
        
        openai_key = input("Enter OpenAI API key: ").strip()
        if not openai_key:
            openai_key = "your-openai-key"
            print("Warning: Using placeholder API key")
        
        await run_daily_analysis(room_url, openai_key)
    else:
        print("Invalid mode selected")


if __name__ == "__main__":
    asyncio.run(main())
