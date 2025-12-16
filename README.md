# Claimant Behavior Analysis System

A Python-based system for analyzing human behavior in video streams to detect potential deception indicators during insurance claim interviews.

**Features both local testing mode (video files/webcam) and production mode (Daily.co live streaming).**

## Features

- **Video File Processing**: Analyze pre-recorded video files (LOCAL TEST MODE)
- **Live Webcam Analysis**: Real-time analysis from webcam feed (LOCAL TEST MODE)
- **Daily.co Live Streaming**: Real-time analysis of video calls (PRODUCTION MODE)
- **Behavior Detection**:
  - Face detection and tracking
  - Eye contact monitoring
  - Engagement scoring
  - Deception risk indicators
- **Visual Annotations**: Real-time overlay of analysis results on video
- **Comprehensive Reports**: JSON reports with detailed frame-by-frame analysis

## Setup

### Prerequisites

- Python 3.8 or higher
- Webcam (for live analysis mode)

### Installation

1. **Run the setup script** (recommended):

   ```powershell
   .\setup.ps1
   ```

2. **Manual setup** (alternative):

   ```powershell
   # Create virtual environment
   python -m venv venv

   # Activate virtual environment
   .\venv\Scripts\Activate.ps1

   # Install dependencies
   pip install -r requirements.txt
   ```

## Usage

### Activate Virtual Environment

Before running the application, activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### Run the Application

```powershell
python index.py
```

### Modes

The application offers three modes:

#### 1. Video File Processing (LOCAL TEST MODE)

- Select mode `1` when prompted
- Enter the path to your video file
- The system will:
  - Process each frame
  - Display annotated video in real-time
  - Save annotated video to `output/` directory
  - Generate a detailed JSON report

**Example:**

```
Enter mode (1, 2, or 3): 1
Enter video file path: C:\Videos\interview.mp4
```

#### 2. Live Webcam Analysis (LOCAL TEST MODE)

- Select mode `2` when prompted
- Enter duration in seconds (default: 60)
- The system will:
  - Capture live webcam feed
  - Display real-time analysis
  - Generate summary report after completion

**Example:**

```
Enter mode (1, 2, or 3): 2
Enter duration in seconds (default 60): 120
```

#### 3. Daily.co Live Streaming (PRODUCTION MODE)

- Select mode `3` when prompted
- Enter your Daily.co room URL
- Enter your OpenAI API key
- The system will:
  - Join the Daily.co video call as an AI bot
  - Analyze participant video streams in real-time
  - Use Pipecat pipeline for voice AI integration
  - Process behavior analysis with LLM context

**Example:**

```
Enter mode (1, 2, or 3): 3
Enter Daily.co room URL: https://your-domain.daily.co/interview-room
Enter OpenAI API key: sk-...
```

### Controls

- Press `q` during video playback to stop processing early
- The analysis window shows:
  - Number of faces detected
  - Eye contact status
  - Engagement score (0-1)

## Output

### Annotated Video

- Location: `output/analyzed_<original_filename>.mp4`
- Contains visual overlays showing:
  - Face detection boxes (green)
  - Eye detection boxes (blue)
  - Real-time metrics

### Analysis Report

- Location: `output/analysis_report_<timestamp>.json`
- Contains:
  - Frame-by-frame analysis
  - Engagement scores
  - Eye contact percentage
  - Deception risk score
  - Detailed behavior indicators

### Sample Report Structure

```json
{
  "total_frames_analyzed": 1500,
  "average_engagement_score": 0.85,
  "eye_contact_percentage": 72.5,
  "gaze_away_count": 412,
  "deception_risk_score": 23.4,
  "detailed_results": [...]
}
```

## Behavior Indicators

The system analyzes the following deception indicators:

1. **No Eye Contact**: Subject not looking at camera
2. **Multiple People**: More than one person in frame
3. **No Face Detected**: Subject not visible or turned away
4. **Low Engagement**: Calculated from face presence and positioning

## Deception Risk Score

The deception risk score (0-100%) is calculated based on:

- Frequency of eye contact avoidance
- Consistency of face detection
- Overall engagement levels
- Presence of multiple people

**Interpretation:**

- 0-25%: Low risk
- 25-50%: Moderate risk
- 50-75%: High risk
- 75-100%: Very high risk

## Testing

### Test with Sample Video

1. Download a sample video or use your own
2. Run the application in video mode
3. Check the `output/` directory for results

### Test with Webcam

1. Ensure webcam is connected
2. Run the application in webcam mode
3. Perform various actions (look away, cover face, etc.) to test detection

## Troubleshooting

### Virtual Environment Issues

If you encounter execution policy errors on Windows:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### OpenCV Display Issues

If the video window doesn't appear:

- Ensure you're not running in a headless environment
- Comment out the `cv2.imshow()` lines for headless processing

### Video File Not Found

- Use absolute paths for video files
- Remove quotes around the path when entering
- Ensure the file format is supported (mp4, avi, mov, etc.)

## Dependencies

### Local Testing Mode

- **opencv-python**: Computer vision and video processing
- **numpy**: Numerical computations

### Production Mode (Daily.co)

- **pipecat-ai**: Pipeline framework for AI voice/video processing
- **daily-python**: Daily.co Python SDK for video calls
- **openai**: OpenAI API for LLM integration

## Future Enhancements

- Advanced emotion detection using MediaPipe
- Voice analysis for additional deception indicators
- Machine learning-based risk assessment
- PDF report generation with consent forms

## License

This is a development/testing version for insurance claim analysis purposes.

## Support

For issues or questions, please contact your system administrator.
