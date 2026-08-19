document.addEventListener('DOMContentLoaded', async () => {
    console.log("Z1one frontend initialized");

    if (typeof window.loadFaceModels === 'function') {
        const ok = await window.loadFaceModels();
        console.log('Face models loaded:', ok);
    }

    async function openCamera() {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ video: true });
            const camPreview = document.getElementById('camera-preview');
            const camOverlay = document.getElementById('camera-overlay');
            if (camPreview && camOverlay) {
                camPreview.srcObject = stream;
                camOverlay.classList.add('active');
                if (typeof window.startFaceDetection === 'function') {
                    camPreview.onloadedmetadata = () => {
                        camPreview.play();
                        window.startFaceDetection(camPreview);
                        console.log('[Camera] Face detection started automatically');
                    };
                }
            }
            return stream;
        } catch (err) {
            console.warn('[Camera] Could not auto-start camera:', err);
            return null;
        }
    }

    const aiStatus = document.getElementById('ai-status');
    const userText = document.getElementById('user-text');
    const aiResponseText = document.getElementById('ai-response-text');
    const aiOrbElement = document.getElementById('ai-orb-element');
    const audioPlayer = document.getElementById('audio-player');
    const recordButton = document.getElementById('record-btn');
    const orbGlow = document.getElementById('orb-glow');
    const historyButton = document.getElementById('history-btn');
    const cameraButton = document.getElementById('camera-btn');
    const appBody = document.getElementById('app-body');
    const cameraOverlay = document.getElementById('camera-overlay');
    const cameraPreview = document.getElementById('camera-preview');
    const miniOrb = document.getElementById('mini-orb');
    const statusText = document.getElementById('status-text');
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const historyModal = document.getElementById('history-modal');
    const closeHistoryBtn = document.getElementById('close-history-btn');
    const clearHistoryBtn = document.getElementById('clear-history-btn');
    const historyContainer = document.getElementById('history-container');

    function showToast(message, type = 'info') {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.textContent = message;
        document.body.appendChild(toast);

        setTimeout(() => toast.classList.add('show'), 10);
        setTimeout(() => {
            toast.classList.remove('show');
            setTimeout(() => toast.remove(), 300);
        }, 3000);
    }

    let appState = 'idle';
    let isMinimized = false;
    let cameraStream = null;
    let isCameraOpen = false;
    let lastProactiveEmotions = {};
    const PROACTIVE_COOLDOWN = 30000;
    let silenceCount = 0;
    let modelsReady = false;
    const socket = io();

    openCamera().then(stream => {
        if (stream) {
            cameraStream = stream;
            isCameraOpen = true;
            const camBtn = document.getElementById('camera-btn');
            if (camBtn) {
                camBtn.innerHTML = '<span class="material-symbols-outlined">camera</span><span class="btn-text"></span>';
            }
        }
    });

    socket.on('connect', () => {
        console.log('Connected to server');
    });

    socket.on('disconnect', () => {
        console.log('Disconnected from server');
        aiStatus.innerText = "Connection lost...";
        aiStatus.style.color = 'var(--emotion-angry)';
        modelsReady = false;
    });

    socket.on('sys_status', (data) => {
        console.log('System Status:', data.status);
        aiStatus.innerText = data.status;
    });

    socket.on('models_ready', () => {
        console.log('Models are ready!');
        modelsReady = true;
        aiStatus.innerText = "Waiting for you...";
    });

    function setState(newState) {
        appState = newState;
        document.body.classList.remove('orb-listening', 'orb-processing', 'orb-speaking');
        if (newState === 'idle') {
            aiStatus.innerText = "Waiting for you...";
            aiStatus.style.color = 'var(--text-primary)';
        } else if (newState === 'listening') {
            document.body.classList.add('orb-listening');
            aiStatus.innerText = "Listening to you...";
            aiStatus.style.color = 'var(--emotion-happy)';
        } else if (newState === 'processing') {
            document.body.classList.add('orb-processing');
            aiStatus.innerText = "Thinking for you...";
            aiStatus.style.color = 'var(--emotion-neutral)';
        } else if (newState === 'speaking') {
            document.body.classList.add('orb-speaking');
            aiStatus.innerText = "Speaking to you...";
            aiStatus.style.color = 'var(--emotion-happy)';
        }
    }

    function blobToBase64(blob) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onloadend = () => {
                const base64 = reader.result.split(',')[1];
                resolve(base64);
            };
            reader.onerror = reject;
            reader.readAsDataURL(blob);
        });
    }

    let mediaRecorder;
    let audioChunks = [];

    navigator.mediaDevices.getUserMedia({
        audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true
        }
    })
        .then(stream => {
            mediaRecorder = new MediaRecorder(stream);

            mediaRecorder.ondataavailable = event => {
                if (event.data.size > 0) {
                    audioChunks.push(event.data);
                }
            };

            mediaRecorder.onstop = async () => {
                const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                audioChunks = [];

                try {
                    const base64Audio = await blobToBase64(audioBlob);
                    const currentEmotion = window.getCurrentEmotion ? window.getCurrentEmotion() : 'neutral';
                    const thinkingModeInput = document.getElementById('thinking-mode-selector');
                    const thinkingMode = thinkingModeInput ? thinkingModeInput.value : 'default';

                    socket.emit('command', {
                        audio_data: base64Audio,
                        face_emotion: currentEmotion,
                        thinking_mode: thinkingMode
                    });
                } catch (e) {
                    console.error("Failed to process audio blob:", e);
                    setState('idle');
                }
            };
        })
        .catch(error => {
            console.error("Error accessing microphone:", error);
            aiStatus.innerText = "Please allow microphone access.";
            aiStatus.style.color = "var(--emotion-angry)";
        });

    const isBusy = () => appState === 'processing' || appState === 'speaking';

    const startRecording = (e) => {
        if (e) e.preventDefault();
        if (!modelsReady) {
            showToast('Please wait — AI Models are still loading.', 'info');
            return;
        }
        if (isBusy()) {
            showToast('Please wait — Z1one is still processing.', 'info');
            return;
        }
        if (mediaRecorder && mediaRecorder.state === 'inactive') {
            audioChunks = [];
            mediaRecorder.start();
            setState('listening');
            userText.classList.add('hidden');
            aiResponseText.classList.add('hidden');
            try {
                const ctx = new (window.AudioContext || window.webkitAudioContext)();
                const osc = ctx.createOscillator();
                const gainNode = ctx.createGain();

                osc.type = 'sine';
                osc.frequency.setValueAtTime(1200, ctx.currentTime);
                osc.frequency.exponentialRampToValueAtTime(1600, ctx.currentTime + 0.05);

                gainNode.gain.setValueAtTime(0.05, ctx.currentTime);
                gainNode.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.1);

                osc.connect(gainNode);
                gainNode.connect(ctx.destination);
                osc.start();
                osc.stop(ctx.currentTime + 0.1);
            } catch (err) { }
        }
    };

    const stopRecording = (e) => {
        if (e) e.preventDefault();
        if (mediaRecorder && mediaRecorder.state === 'recording') {
            mediaRecorder.stop();
            setState('processing');
        }
    };

    recordButton.addEventListener('mousedown', startRecording);
    recordButton.addEventListener('touchstart', startRecording, { passive: false });
    recordButton.addEventListener('mouseup', stopRecording);
    recordButton.addEventListener('touchend', stopRecording, { passive: false });
    recordButton.addEventListener('mouseleave', stopRecording);
    recordButton.addEventListener('touchcancel', stopRecording, { passive: false });
    recordButton.addEventListener('contextmenu', e => e.preventDefault());

    socket.on('interim_update', data => {
        if (data.user_text) {
            userText.innerText = '"' + data.user_text + '"';
            userText.classList.remove('hidden');
            const miniUserText = document.getElementById('mini-orb-user-text');
            if (miniUserText) miniUserText.innerText = '"' + data.user_text + '"';
        }
    });

    let hasInteracted = false;
    document.addEventListener('click', () => {
        hasInteracted = true;
    }, { once: true });

    let continuousListeningMode = false;

    const openRedirect = (url, title) => {
        if (!url) return;
        const label = title || 'saved link';
        console.log('Opening link after speech:', label, url);
        showToast('Opening ' + label, 'info');
        const newWin = window.open(url, '_blank', 'noopener,noreferrer');
        if (!newWin) {
            showToast('Pop-up blocked — tap the link below to open ' + label, 'error');
            const fallback = document.createElement('a');
            fallback.href = url;
            fallback.target = '_blank';
            fallback.rel = 'noopener noreferrer';
            fallback.textContent = 'Open: ' + label;
            fallback.className = 'redirect-fallback-link';
            fallback.style.cssText = [
                'position:fixed', 'bottom:72px', 'left:50%', 'transform:translateX(-50%)',
                'z-index:10000', 'padding:12px 20px', 'background:#3b82f6', 'color:#fff',
                'border-radius:8px', 'text-decoration:none', 'font-size:14px', 'box-shadow:0 4px 12px rgba(0,0,0,0.25)'
            ].join(';');
            document.body.appendChild(fallback);
            fallback.addEventListener('click', () => setTimeout(() => fallback.remove(), 300));
            setTimeout(() => fallback.remove(), 15000);
        }
        continuousListeningMode = false;
    };

    socket.on('response', data => {
        console.log('Received response from server:', data);
        setState('speaking');
        if (data.user_text) {
            userText.innerText = '"' + data.user_text + '"';
            userText.classList.remove('hidden');
            const miniUserText = document.getElementById('mini-orb-user-text');
            if (miniUserText) miniUserText.innerText = '"' + data.user_text + '"';
        }
        if (data.text) {
            aiResponseText.innerText = data.text;
            aiResponseText.classList.remove('hidden');
            const miniAiText = document.getElementById('mini-orb-ai-text');
            if (miniAiText) miniAiText.innerText = data.text;
        }

        const redirectUrl = data.redirect_url || null;
        const redirectTitle = data.redirect_title || null;

        if (data.is_silence) {
            silenceCount++;
            if (silenceCount >= 2) {
                continuousListeningMode = false;
                silenceCount = 0;
                console.log("[Silence] Too many silences, disabling continuous listening.");
            }
        } else {
            silenceCount = 0;
        }

        if (data.audio) {
            audioPlayer.src = data.audio + '?t=' + Date.now();

            const playPromise = audioPlayer.play();
            if (playPromise !== undefined) {
                playPromise.catch(e => {
                    console.warn("Audio blocked by browser Autoplay Policy:", e);
                    if (!hasInteracted) {
                        showToast("Please click anywhere on the page to enable audio.", "error");
                        aiStatus.innerText = "Click to enable audio!";
                        aiStatus.style.color = "var(--emotion-angry)";
                        continuousListeningMode = false;
                    } else {
                        showToast("Audio playback failed.", "error");
                        setState('idle');
                        continuousListeningMode = false;
                    }
                });
            }

            const onSpeechEnd = () => {
                setState('idle');
                openRedirect(redirectUrl, redirectTitle);

                if (data.proactive && wakewordPendingListen) {
                    wakewordPendingListen = false;
                    console.log('[Wakeword] AI greeting done → auto-starting recording for user...');
                    setTimeout(() => {
                        if (appState === 'idle' && mediaRecorder && mediaRecorder.state === 'inactive') {
                            startRecording();
                            aiStatus.innerText = "I'm listening... speak now!";
                            aiStatus.style.color = 'var(--emotion-happy)';
                            setTimeout(() => {
                                if (appState === 'listening') stopRecording();
                            }, 6000);
                        }
                    }, 300);
                } else if (continuousListeningMode) {
                    setTimeout(() => {
                        if (appState === 'idle') {
                            startRecording();
                            setTimeout(() => {
                                if (appState === 'listening') stopRecording();
                            }, 5000);
                        }
                    }, 500);
                }
            };
            audioPlayer.addEventListener('ended', onSpeechEnd, { once: true });
            audioPlayer.addEventListener('error', () => {
                console.error("Audio error event");
                showToast("Audio error occurred", 'error');
                setState('idle');
                wakewordPendingListen = false;
                openRedirect(redirectUrl, redirectTitle);
                continuousListeningMode = false;
            }, { once: true });
        } else {
            if (redirectUrl) {
                openRedirect(redirectUrl, redirectTitle);
            }

            if (data.proactive && wakewordPendingListen) {
                wakewordPendingListen = false;
                console.log('[Wakeword] No audio, auto-starting recording...');
                setTimeout(() => {
                    setState('idle');
                    if (appState === 'idle' && mediaRecorder && mediaRecorder.state === 'inactive') {
                        startRecording();
                        aiStatus.innerText = "I'm listening... speak now!";
                        aiStatus.style.color = 'var(--emotion-happy)';
                        setTimeout(() => {
                            if (appState === 'listening') stopRecording();
                        }, 6000);
                    }
                }, 500);
            } else {
                setTimeout(() => {
                    setState('idle');
                    if (continuousListeningMode) {
                        startRecording();
                        setTimeout(() => {
                            if (appState === 'listening') stopRecording();
                        }, 5000);
                    }
                }, data.is_silence ? 500 : 3000);
            }
        }

        if (data.proactive) {
            console.log("AI initiated proactive conversation.");
        }
    });

    socket.on('error', err => {
        console.error('Error from server:', err);
        showToast(err.message || "An error occurred", 'error');
        aiStatus.innerText = err.message || "An error occurred.";
        aiStatus.style.color = "var(--emotion-angry)";
        continuousListeningMode = false;
        setTimeout(() => {
            aiStatus.style.color = 'var(--text-primary)';
            setState('idle');
        }, 3000);
    });

    let isListeningActive = true;
    let wakewordPendingListen = false;

    socket.on('wakeword_detected', data => {
        console.log('Wakeword detected!', data);

        if (isBusy()) {
            console.log('[Wakeword] Ignored — system busy.');
            return;
        }

        if (!isListeningActive) {
            socket.emit('toggle_listening', { active: true });
        }

        continuousListeningMode = true;
        wakewordPendingListen = true;

        if (!isCameraOpen) {
            const camBtn = document.getElementById('camera-btn');
            if (camBtn) camBtn.click();
        }

        setTimeout(() => {
            const currentEmotion = window.getCurrentEmotion ? window.getCurrentEmotion() : 'neutral';
            console.log('[Wakeword] Sending proactive_emotion with face:', currentEmotion);
            socket.emit('proactive_emotion', { face_emotion: currentEmotion, is_wakeword: true });
        }, 500);
    });

    socket.on('listening_status', data => {
        console.log('[Listening Status]', data.active ? 'ACTIVE' : 'PAUSED');
        isListeningActive = data.active;

        if (!data.active && mediaRecorder && mediaRecorder.state !== 'inactive') {
            console.log('[Listening Status] Stopping recording - listening disabled');
            mediaRecorder.stop();
        }
    });

    setInterval(() => {
        if (appState === 'idle' && isCameraOpen) {
            const currentEmotion = window.getCurrentEmotion ? window.getCurrentEmotion() : 'neutral';
            if (['sad', 'angry', 'stressed', 'scared'].includes(currentEmotion)) {
                const now = Date.now();
                if (!lastProactiveEmotions[currentEmotion] ||
                    now - lastProactiveEmotions[currentEmotion] > PROACTIVE_COOLDOWN) {
                    lastProactiveEmotions[currentEmotion] = now;
                    socket.emit('proactive_emotion', { face_emotion: currentEmotion });
                }
            }
        }
    }, 10000);

    cameraButton.addEventListener('click', async () => {
        const btnText = cameraButton.querySelector('.btn-text');
        if (!isCameraOpen) {
            try {
                cameraStream = await navigator.mediaDevices.getUserMedia({ video: true });
                cameraPreview.srcObject = cameraStream;
                cameraOverlay.classList.add('active');
                if (window.startFaceDetection) {
                    window.startFaceDetection(cameraPreview);
                }
                cameraButton.innerHTML = '<span class="material-symbols-outlined">camera</span><span class="btn-text"></span>';
                isCameraOpen = true;
            } catch (err) {
                console.error("Error accessing camera:", err);
            }
        } else {
            if (cameraStream) {
                cameraStream.getTracks().forEach(track => track.stop());
            }
            cameraPreview.srcObject = null;
            cameraOverlay.classList.remove('active');
            if (window.stopFaceDetection) {
                window.stopFaceDetection();
            }
            cameraButton.innerHTML = '<span class="material-symbols-outlined">camera</span><span class="btn-text"></span>';
            isCameraOpen = false;
        }
    });

    let lastClearedId = -1;
    let currentMaxHistoryId = -1;

    socket.on('history_data', data => {
        if (!historyContainer) return;
        historyContainer.innerHTML = '';

        if (data.history && data.history.length > 0) {
            const maxId = Math.max(...data.history.map(item => item.id));
            if (maxId > currentMaxHistoryId) {
                currentMaxHistoryId = maxId;
            }
        }

        const filteredHistory = (data.history || []).filter(item => item.id > lastClearedId);

        if (filteredHistory.length > 0) {
            filteredHistory.forEach(item => {
                const div = document.createElement('div');
                div.className = 'history-item';
                div.innerHTML = `
                    <div class="history-user">You: ${item.user_text}</div>
                    <div class="history-ai">Z1one: ${item.ai_text}</div>
                    <div class="history-time">${new Date(item.timestamp).toLocaleString()}</div>
                `;
                historyContainer.appendChild(div);
            });
            historyContainer.scrollTop = historyContainer.scrollHeight;
        } else {
            historyContainer.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">No history yet.</p>';
        }
    });

    function toggleHistory() {
        if (historyModal.classList.contains('hidden')) {
            historyModal.classList.remove('hidden');
            socket.emit('get_history');
        } else {
            historyModal.classList.add('hidden');
        }
    }

    if (historyButton) {
        historyButton.addEventListener('click', toggleHistory);
    }

    if (closeHistoryBtn) {
        closeHistoryBtn.addEventListener('click', () => {
            historyModal.classList.add('hidden');
        });
    }

    if (clearHistoryBtn) {
        clearHistoryBtn.addEventListener('click', () => {
            lastClearedId = currentMaxHistoryId;
            if (historyContainer) {
                historyContainer.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">History cleared from UI.</p>';
            }
            if (userText) userText.classList.add('hidden');
            if (aiResponseText) aiResponseText.classList.add('hidden');
            if (aiStatus) aiStatus.innerText = "Waiting for you...";
        });
    }

    const linksBtn = document.getElementById('links-btn');
    const linksModal = document.getElementById('links-modal');
    const closeLinksBtn = document.getElementById('close-links-btn');
    const linksContainer = document.getElementById('links-container');

    const EMOTION_OPTIONS = ['positive', 'negative', 'neutral', 'happy', 'sad', 'angry', 'excited', 'fearful', 'surprised', 'disgusted'];

    function renderLinks(links) {
        if (!linksContainer) return;
        if (!links || links.length === 0) {
            linksContainer.innerHTML = '<p class="empty-state">No saved links yet.</p>';
            return;
        }
        linksContainer.innerHTML = '';
        links.forEach(link => {
            const card = document.createElement('div');
            card.className = 'link-card';
            card.dataset.id = link.id;

            const emotionOpts = EMOTION_OPTIONS.map(e =>
                `<option value="${e}" ${e === link.emotion ? 'selected' : ''}>${e}</option>`
            ).join('');

            card.innerHTML = `
                <div class="link-card-header">
                    <span class="link-emotion-badge emotion-${link.emotion} js-emotion-badge">${link.emotion}</span>
                    <span class="link-platform js-platform-text">${link.platform}</span>
                    <button class="link-edit-toggle" title="Edit all fields"><span class="material-symbols-outlined">edit</span></button>
                </div>

                <div class="link-title-row">
                    <input class="link-title-input" type="text" value="${link.title || 'Untitled'}" data-original="${link.title || 'Untitled'}" placeholder="Title">
                </div>

                <div class="link-edit-fields hidden">
                    <label class="link-field-label">URL</label>
                    <input class="link-url-input link-field-input" type="text" value="${link.url}" placeholder="https://...">
                    <label class="link-field-label">Emotion</label>
                    <select class="link-emotion-select link-field-input">${emotionOpts}</select>
                    <label class="link-field-label">Platform</label>
                    <input class="link-platform-input link-field-input" type="text" value="${link.platform}" placeholder="e.g. youtube">
                </div>

                <a class="link-url-display js-url-display" href="${link.url}" target="_blank" rel="noopener noreferrer">
                    ${link.url.length > 55 ? link.url.slice(0, 55) + '…' : link.url}
                </a>
                <div class="link-card-actions">
                    <button class="link-save-btn"><span class="material-symbols-outlined">check</span> Save</button>
                    <button class="link-delete-btn"><span class="material-symbols-outlined">delete</span> Delete</button>
                </div>
            `;

            card.querySelector('.link-edit-toggle').addEventListener('click', () => {
                const fields = card.querySelector('.link-edit-fields');
                fields.classList.toggle('hidden');
            });

            card.querySelector('.link-save-btn').addEventListener('click', () => {
                const payload = { id: link.id };
                const newTitle = card.querySelector('.link-title-input').value.trim();
                const newUrl = card.querySelector('.link-url-input').value.trim();
                const newEmotion = card.querySelector('.link-emotion-select').value;
                const newPlatform = card.querySelector('.link-platform-input').value.trim();

                if (newTitle) payload.title = newTitle;
                if (newUrl) payload.url = newUrl;
                if (newEmotion) payload.emotion = newEmotion;
                if (newPlatform) payload.platform = newPlatform;

                socket.emit('update_saved_link', payload);
            });

            card.querySelector('.link-delete-btn').addEventListener('click', () => {
                const title = card.querySelector('.link-title-input').value || link.title;
                if (confirm(`Delete "${title}"?`)) {
                    socket.emit('delete_saved_link', { id: link.id });
                }
            });

            linksContainer.appendChild(card);
        });
    }

    socket.on('saved_links_data', data => {
        renderLinks(data.links || []);
    });

    socket.on('link_update_result', data => {
        if (data.success) {
            showToast('Link updated!', 'info');
            const lnk = data.link || {};
            const card = linksContainer.querySelector(`[data-id="${lnk.id}"]`);
            if (card && lnk.id) {
                if (lnk.title) {
                    const inp = card.querySelector('.link-title-input');
                    if (inp) { inp.value = lnk.title; inp.dataset.original = lnk.title; }
                }
                if (lnk.url) {
                    const urlDisp = card.querySelector('.js-url-display');
                    if (urlDisp) { urlDisp.href = lnk.url; urlDisp.textContent = lnk.url.length > 55 ? lnk.url.slice(0, 55) + '…' : lnk.url; }
                    const urlInp = card.querySelector('.link-url-input');
                    if (urlInp) urlInp.value = lnk.url;
                }
                if (lnk.emotion) {
                    const badge = card.querySelector('.js-emotion-badge');
                    if (badge) { badge.textContent = lnk.emotion; badge.className = `link-emotion-badge emotion-${lnk.emotion} js-emotion-badge`; }
                }
                if (lnk.platform) {
                    const platText = card.querySelector('.js-platform-text');
                    if (platText) platText.textContent = lnk.platform;
                    const platInp = card.querySelector('.link-platform-input');
                    if (platInp) platInp.value = lnk.platform;
                }
                card.querySelector('.link-edit-fields').classList.add('hidden');
            }
        } else {
            showToast('Failed to update: ' + (data.message || 'unknown error'), 'error');
        }
    });

    socket.on('link_deleted', data => {
        showToast('Link deleted.', 'info');
        const card = linksContainer.querySelector(`[data-id="${data.id}"]`);
        if (card) card.remove();
        if (linksContainer.querySelectorAll('.link-card').length === 0) {
            linksContainer.innerHTML = '<p class="empty-state">No saved links yet.</p>';
        }
    });

    if (linksBtn) {
        linksBtn.addEventListener('click', () => {
            if (linksModal.classList.contains('hidden')) {
                linksModal.classList.remove('hidden');
                socket.emit('get_saved_links');
            } else {
                linksModal.classList.add('hidden');
            }
        });
    }
    if (closeLinksBtn) {
        closeLinksBtn.addEventListener('click', () => linksModal.classList.add('hidden'));
    }

    if (chatForm) {

        chatForm.addEventListener('submit', (e) => {
            e.preventDefault();
            if (!modelsReady) {
                showToast('Please wait — AI Models are still loading.', 'info');
                return;
            }
            if (isBusy()) {
                showToast('Please wait — Z1one is still processing.', 'info');
                return;
            }
            const text = chatInput.value.trim();
            if (text) {
                const currentEmotion = window.getCurrentEmotion ? window.getCurrentEmotion() : 'neutral';
                const thinkingModeInput = document.getElementById('thinking-mode-selector');
                const thinkingMode = thinkingModeInput ? thinkingModeInput.value : 'default';

                socket.emit('text_command', {
                    text: text,
                    face_emotion: currentEmotion,
                    thinking_mode: thinkingMode
                });
                chatInput.value = '';
                setState('processing');
                userText.innerText = '"' + text + '"';
                userText.classList.remove('hidden');
                aiResponseText.classList.add('hidden');
                const miniUserText = document.getElementById('mini-orb-user-text');
                if (miniUserText) miniUserText.innerText = '"' + text + '"';
                const miniAiText = document.getElementById('mini-orb-ai-text');
                if (miniAiText) miniAiText.innerText = '...';
            }
        });
    }

    const minimizeAppBtn = document.getElementById('minimize-app-btn');
    const exitAppBtn = document.getElementById('exit-app-btn');

    if (minimizeAppBtn) {
        minimizeAppBtn.addEventListener('click', () => {
            console.log("Minimize clicked");
            isMinimized = true;
            document.getElementById('app-body').classList.add('app-minimized');
            sessionStorage.setItem('z1one-minimized', 'true');
            // Make html element transparent too — pywebview needs both html+body
            // to have background:transparent for proper see-through rendering
            document.documentElement.style.background = 'transparent';
            document.documentElement.style.backgroundColor = 'transparent';
            document.documentElement.classList.add('app-minimized');
            // Delay so CSS transition finishes before calling native window API
            setTimeout(() => {
                if (window.pywebview) {
                    window.pywebview.api.minimize();
                } else {
                    socket.emit('window_minimize');
                }
            }, 200);
        });
    }

    if (exitAppBtn) {
        exitAppBtn.addEventListener('click', () => {
            if (window.pywebview) {
                window.pywebview.api.exit();
            } else {
                console.log("Exit clicked - not in desktop mode");
            }
        });
    }

    const miniOrbCore = document.getElementById('mini-orb-core');
    const miniOrbMicBtn = document.getElementById('mini-orb-mic-btn');
    const miniOrbChatBtn = document.getElementById('mini-orb-chat-btn');
    const miniOrbMaximizeBtn = document.getElementById('mini-orb-maximize-btn');

    if (miniOrbCore) {
        miniOrbCore.addEventListener('click', (e) => {
            e.stopPropagation();
            if (miniOrb) miniOrb.classList.toggle('menu-open');
        });
    }

    if (miniOrbMaximizeBtn) {
        miniOrbMaximizeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (miniOrb) miniOrb.classList.remove('menu-open');
            isMinimized = false;
            document.getElementById('app-body').classList.remove('app-minimized');
            sessionStorage.removeItem('z1one-minimized');
            // Restore html background
            document.documentElement.style.background = '';
            document.documentElement.style.backgroundColor = '';
            document.documentElement.classList.remove('app-minimized');
            setTimeout(() => {
                if (window.pywebview) {
                    window.pywebview.api.restore();
                } else {
                    socket.emit('window_restore');
                }
            }, 50);
        });
    }

    if (miniOrbMicBtn) {
        miniOrbMicBtn.addEventListener('mousedown', startRecording);
        miniOrbMicBtn.addEventListener('touchstart', startRecording, { passive: false });
        miniOrbMicBtn.addEventListener('mouseup', stopRecording);
        miniOrbMicBtn.addEventListener('touchend', stopRecording, { passive: false });
        miniOrbMicBtn.addEventListener('mouseleave', stopRecording);
        miniOrbMicBtn.addEventListener('touchcancel', stopRecording, { passive: false });
        miniOrbMicBtn.addEventListener('contextmenu', e => e.preventDefault());
    }

    if (miniOrbChatBtn) {
        miniOrbChatBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const chatbox = document.getElementById('mini-orb-chatbox');
            if (chatbox) {
                chatbox.classList.toggle('open');
                if (chatbox.classList.contains('open')) {
                    setTimeout(() => {
                        document.getElementById('mini-orb-chat-input').focus();
                    }, 100);
                }
            }
        });
    }

    const miniOrbTranscriptBtn = document.getElementById('mini-orb-transcript-btn');
    if (miniOrbTranscriptBtn) {
        miniOrbTranscriptBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const transcriptBox = document.getElementById('mini-orb-transcript');
            if (transcriptBox) {
                transcriptBox.classList.toggle('open');
            }
        });
    }

    const closeMiniTranscriptBtn = document.getElementById('close-mini-transcript-btn');
    if (closeMiniTranscriptBtn) {
        closeMiniTranscriptBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const transcriptBox = document.getElementById('mini-orb-transcript');
            if (transcriptBox) {
                transcriptBox.classList.remove('open');
            }
        });
    }

    const closeMiniChatboxBtn = document.getElementById('close-mini-chatbox-btn');
    if (closeMiniChatboxBtn) {
        closeMiniChatboxBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            const chatbox = document.getElementById('mini-orb-chatbox');
            if (chatbox) {
                chatbox.classList.remove('open');
            }
        });
    }

    const miniOrbChatForm = document.getElementById('mini-orb-chat-form');
    const miniOrbChatInput = document.getElementById('mini-orb-chat-input');

    if (miniOrbChatForm) {
        miniOrbChatForm.addEventListener('submit', (e) => {
            e.stopPropagation();
            e.preventDefault();
            if (isBusy()) {
                showToast('Please wait — Z1one is still processing.', 'info');
                return;
            }
            const text = miniOrbChatInput.value.trim();
            if (text) {
                const currentEmotion = window.getCurrentEmotion ? window.getCurrentEmotion() : 'neutral';
                const thinkingModeInput = document.getElementById('thinking-mode-selector');
                const thinkingMode = thinkingModeInput ? thinkingModeInput.value : 'default';

                socket.emit('text_command', {
                    text: text,
                    face_emotion: currentEmotion,
                    thinking_mode: thinkingMode
                });
                miniOrbChatInput.value = '';
                setState('processing');
                userText.innerText = '"' + text + '"';
                userText.classList.remove('hidden');
                aiResponseText.classList.add('hidden');

                const miniUserText = document.getElementById('mini-orb-user-text');
                if (miniUserText) miniUserText.innerText = '"' + text + '"';
                const miniAiText = document.getElementById('mini-orb-ai-text');
                if (miniAiText) miniAiText.innerText = '...';

                document.getElementById('mini-orb-chatbox').classList.remove('open');
                if (miniOrb) miniOrb.classList.remove('menu-open');
            }
        });
    }

    document.addEventListener('click', (e) => {
        if (miniOrb && miniOrb.classList.contains('menu-open') && !miniOrb.contains(e.target)) {
            miniOrb.classList.remove('menu-open');
            const chatbox = document.getElementById('mini-orb-chatbox');
            if (chatbox) chatbox.classList.remove('open');
            const transcriptBox = document.getElementById('mini-orb-transcript');
            if (transcriptBox) transcriptBox.classList.remove('open');
        }
    });

    if (sessionStorage.getItem('z1one-minimized') === 'true') {
        isMinimized = true;
        document.getElementById('app-body').classList.add('app-minimized');
        document.documentElement.classList.add('app-minimized');
    }

    if (exitAppBtn) {
        exitAppBtn.addEventListener('click', () => {
            console.log("Exit clicked");
            fetch('/shutdown', { method: 'POST' })
                .then(() => {
                    window.close();
                })
                .catch(() => {
                    window.close();
                });
        });
    }

    const thinkingModeDropdown = document.getElementById('thinking-mode-dropdown');
    const thinkingModeBtn = document.getElementById('thinking-mode-btn');
    const thinkingModeMenu = document.getElementById('thinking-mode-menu');
    const thinkingModeInput = document.getElementById('thinking-mode-selector');

    if (thinkingModeBtn && thinkingModeMenu) {
        thinkingModeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            thinkingModeMenu.classList.toggle('hidden');
        });

        document.addEventListener('click', () => {
            if (!thinkingModeMenu.classList.contains('hidden')) {
                thinkingModeMenu.classList.add('hidden');
            }
        });

        thinkingModeMenu.querySelectorAll('.dropdown-item').forEach(item => {
            item.addEventListener('click', (e) => {
                thinkingModeMenu.querySelectorAll('.dropdown-item').forEach(i => i.classList.remove('selected'));
                item.classList.add('selected');
                if (thinkingModeInput) thinkingModeInput.value = item.dataset.value;
                showToast(`Thinking mode set to: ${item.textContent}`, 'info');
            });
        });
    }
});
