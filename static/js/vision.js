let currentEmotion = 'neutral';
let detectionInterval = null;
let isCameraActive = false;
const MODEL_PATH = '/static/js/face-api.js-models';

async function loadFaceModels() {
    if (typeof faceapi === 'undefined') {
        console.warn('face-api.js not loaded. Face detection disabled.');
        return false;
    }
    try {
        await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_PATH);
        await faceapi.nets.faceExpressionNet.loadFromUri(MODEL_PATH);
        console.log('Face-api.js models loaded successfully.');
        return true;
    } catch (err) {
        console.error('Error loading face-api.js models:', err);
        return false;
    }
}

async function startFaceDetection(videoElement) {
    if (typeof faceapi === 'undefined') {
        console.warn('Face models not loaded properly.');
        return;
    }
    
    isCameraActive = true;
    detectionInterval = setInterval(async () => {
        if (!isCameraActive || videoElement.paused || videoElement.ended) return;
        
        try {
            const detection = await faceapi.detectSingleFace(videoElement, new faceapi.TinyFaceDetectorOptions())
                .withFaceExpressions();
                
            if (detection) {
                let maxEmotion = 'neutral';
                let maxScore = 0;
                
                for (const [emotion, score] of Object.entries(detection.expressions)) {
                    if (score > maxScore) {
                        maxScore = score;
                        maxEmotion = emotion;
                    }
                }
                
                if (maxScore > 0.3) {
                    currentEmotion = maxEmotion === 'normal' ? 'neutral' : maxEmotion;
                    if (currentEmotion === 'happiness') currentEmotion = 'happy';
                    if (currentEmotion === 'sadness') currentEmotion = 'sad';
                    if (currentEmotion === 'surprised') currentEmotion = 'excited';
                    if (currentEmotion === 'disgusted') currentEmotion = 'stressed';
                    updateEmotionDisplay(currentEmotion);
                } else {
                    currentEmotion = 'neutral';
                    updateEmotionDisplay('neutral');
                }
            }
            
        } catch (err) {
            console.error('Face detection error:', err);
        }
    }, 500);
}

function stopFaceDetection() {
    isCameraActive = false;
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
    currentEmotion = 'neutral';
    updateEmotionDisplay('neutral');
}

function getCurrentEmotion() {
    return currentEmotion;
}

function updateEmotionDisplay(emotion) {
    const label = document.getElementById('face-emotion-label');
    if (!label) 
        return;
    label.textContent = emotion.charAt(0).toUpperCase() + emotion.slice(1);
    label.className = 'emotion-badge emotion-' + emotion;
}

window.addEventListener('beforeunload', () => {
    stopFaceDetection();
});

window.addEventListener('pagehide', () => {
    stopFaceDetection();
});

window.loadFaceModels = loadFaceModels;
window.startFaceDetection = startFaceDetection;
window.stopFaceDetection = stopFaceDetection;
window.getCurrentEmotion = getCurrentEmotion;