/* ═══════════════════════════════════════════════════════════════════════════
   Vahan Sathi — Frontend Logic
   ═══════════════════════════════════════════════════════════════════════════ */

// ── DOM References ──────────────────────────────────────────────────────────
const splashScreen    = document.getElementById('splashScreen');
const uploadDropzone  = document.getElementById('uploadDropzone');
const fileInput       = document.getElementById('fileInput');
const uploadBtn       = document.getElementById('uploadBtn');
const progressSection = document.getElementById('progressSection');
const progressFill    = document.getElementById('progressFill');
const progressGlow    = document.getElementById('progressGlow');
const progressPercent = document.getElementById('progressPercent');
const progressDetail  = document.getElementById('progressDetail');
const progressTitle   = document.getElementById('progressTitle');
const progressSub     = document.getElementById('progressSubtitle');
const resultSection   = document.getElementById('resultSection');
const mediaContainer  = document.getElementById('mediaContainer');
const downloadCsvBtn  = document.getElementById('downloadCsvBtn');
const newAnalysisBtn  = document.getElementById('newAnalysisBtn');


// ═══════════════════════════════════════════════════════════════════════════
// SPLASH SCREEN — always dismisses, never blocks forever
// ═══════════════════════════════════════════════════════════════════════════
function dismissSplash() {
    if (!splashScreen || splashScreen.dataset.dismissed) return;
    splashScreen.dataset.dismissed = '1';
    splashScreen.classList.add('fade-out');
    setTimeout(() => { splashScreen.style.display = 'none'; }, 650);
}

// Guaranteed dismiss after 2.4s (matches CSS bar animation)
setTimeout(dismissSplash, 2400);

// Also dismiss on page-load (whichever comes first)
window.addEventListener('load', () => setTimeout(dismissSplash, 200));


// ═══════════════════════════════════════════════════════════════════════════
// BROWSE BUTTON
// ═══════════════════════════════════════════════════════════════════════════
uploadBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

// Clicking the whole dropzone also opens the file dialog
uploadDropzone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});


// ═══════════════════════════════════════════════════════════════════════════
// DRAG & DROP
// ═══════════════════════════════════════════════════════════════════════════
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt => {
    uploadDropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
    });
});

['dragenter', 'dragover'].forEach(evt => {
    uploadDropzone.addEventListener(evt, () => uploadDropzone.classList.add('dragover'));
});

['dragleave', 'drop'].forEach(evt => {
    uploadDropzone.addEventListener(evt, () => uploadDropzone.classList.remove('dragover'));
});

uploadDropzone.addEventListener('drop', (e) => {
    if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});


// ═══════════════════════════════════════════════════════════════════════════
// NEW ANALYSIS BUTTON
// ═══════════════════════════════════════════════════════════════════════════
newAnalysisBtn.addEventListener('click', () => {
    resultSection.classList.add('hidden');
    uploadDropzone.classList.remove('hidden');
});


// ═══════════════════════════════════════════════════════════════════════════
// FILE UPLOAD HANDLER
// ═══════════════════════════════════════════════════════════════════════════
async function handleFile(file) {
    const validExts = /\.(jpe?g|png|webp|bmp|gif|mp4|avi|mov|mkv)$/i;
    if (!validExts.test(file.name)) {
        showToast('Unsupported file type. Please upload an image or video.');
        return;
    }

    const isVideo = /\.(mp4|avi|mov|mkv)$/i.test(file.name);

    // Switch to progress view
    uploadDropzone.classList.add('hidden');
    resultSection.classList.add('hidden');
    progressSection.classList.remove('hidden');

    progressTitle.textContent = isVideo ? 'Uploading Video…' : 'Uploading Image…';
    progressSub.textContent   = 'Sending file to server';
    setProgress(0, 'Uploading…');

    const formData = new FormData();
    formData.append('file', file);

    try {
        // ── Upload with XHR for upload-progress tracking ────────────────
        const uploadResult = await uploadWithProgress(formData, (pct) => {
            setProgress(Math.min(pct, 95), `Uploading… ${Math.round(pct)}%`);
        });

        const data = JSON.parse(uploadResult);

        if (data.error) throw new Error(data.error);

        if (data.status === 'processing') {
            // Video — poll backend for frame-by-frame progress
            progressTitle.textContent = 'Processing Video…';
            progressSub.textContent   = 'Neural network analyzing each frame';
            setProgress(0, 'Starting inference…');
            await pollProgress(data.run_id);
        } else {
            // Image — result came back directly
            setProgress(100, 'Analysis complete!');
            await delay(400);
            showResult(data);
        }
    } catch (err) {
        progressSection.classList.add('hidden');
        uploadDropzone.classList.remove('hidden');
        showToast('Error: ' + err.message);
    }

    fileInput.value = '';
}


// ═══════════════════════════════════════════════════════════════════════════
// UPLOAD VIA XHR (for upload progress events)
// ═══════════════════════════════════════════════════════════════════════════
function uploadWithProgress(formData, onProgress) {
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open('POST', '/upload');

        xhr.upload.addEventListener('progress', (e) => {
            if (e.lengthComputable) {
                onProgress((e.loaded / e.total) * 100);
            }
        });

        xhr.addEventListener('load', () => {
            if (xhr.status >= 200 && xhr.status < 300) {
                resolve(xhr.responseText);
            } else {
                try {
                    const err = JSON.parse(xhr.responseText);
                    reject(new Error(err.error || 'Upload failed'));
                } catch {
                    reject(new Error(`Server error (${xhr.status})`));
                }
            }
        });

        xhr.addEventListener('error', () => reject(new Error('Network error')));
        xhr.addEventListener('abort', () => reject(new Error('Upload cancelled')));

        xhr.send(formData);
    });
}


// ═══════════════════════════════════════════════════════════════════════════
// POLL PROGRESS (for video processing)
// ═══════════════════════════════════════════════════════════════════════════
async function pollProgress(runId) {
    return new Promise((resolve, reject) => {
        const interval = setInterval(async () => {
            try {
                const res  = await fetch(`/progress/${runId}`);
                const data = await res.json();

                if (data.status === 'processing') {
                    const pct = data.total > 0
                        ? (data.progress / data.total) * 100
                        : 0;
                    setProgress(pct, data.message || `Frame ${data.progress}/${data.total}`);

                } else if (data.status === 'encoding') {
                    setProgress(96, data.message || 'Encoding to H.264…');

                } else if (data.status === 'complete') {
                    clearInterval(interval);
                    setProgress(100, 'Complete!');
                    await delay(500);
                    showResult(data);
                    resolve();

                } else if (data.status === 'error') {
                    clearInterval(interval);
                    progressSection.classList.add('hidden');
                    uploadDropzone.classList.remove('hidden');
                    showToast('Error: ' + (data.message || 'Unknown error'));
                    reject(new Error(data.message));
                }
            } catch (e) {
                clearInterval(interval);
                progressSection.classList.add('hidden');
                uploadDropzone.classList.remove('hidden');
                showToast('Lost connection to server');
                reject(e);
            }
        }, 600);
    });
}


// ═══════════════════════════════════════════════════════════════════════════
// PROGRESS BAR UPDATE
// ═══════════════════════════════════════════════════════════════════════════
function setProgress(percent, detail) {
    const p = Math.min(100, Math.max(0, percent));
    progressFill.style.width = p + '%';
    progressGlow.style.width = p + '%';
    progressPercent.textContent = Math.round(p) + ' %';
    if (detail) progressDetail.textContent = detail;
}


// ═══════════════════════════════════════════════════════════════════════════
// SHOW RESULT
// ═══════════════════════════════════════════════════════════════════════════
function showResult(data) {
    progressSection.classList.add('hidden');
    mediaContainer.innerHTML = '';

    if (data.type === 'video') {
        const video = document.createElement('video');
        video.src      = data.url;
        video.controls = true;
        video.autoplay = true;
        video.muted    = true;
        video.loop     = true;
        mediaContainer.appendChild(video);
    } else {
        const img = document.createElement('img');
        img.src = data.url;
        img.alt = 'Detection result';
        mediaContainer.appendChild(img);
    }

    downloadCsvBtn.href = data.csv_url;
    resultSection.classList.remove('hidden');
}


// ═══════════════════════════════════════════════════════════════════════════
// TOAST NOTIFICATION
// ═══════════════════════════════════════════════════════════════════════════
function showToast(message) {
    const old = document.querySelector('.toast-notification');
    if (old) old.remove();

    const toast = document.createElement('div');
    toast.className = 'toast-notification';
    toast.textContent = message;
    Object.assign(toast.style, {
        position:      'fixed',
        bottom:        '28px',
        left:          '50%',
        transform:     'translateX(-50%) translateY(20px)',
        padding:       '14px 28px',
        background:    'rgba(239,68,68,.92)',
        color:         '#fff',
        borderRadius:  '12px',
        fontSize:      '.88rem',
        fontWeight:    '600',
        zIndex:        '10000',
        backdropFilter: 'blur(12px)',
        boxShadow:     '0 8px 32px rgba(239,68,68,.3)',
        opacity:       '0',
        transition:    'all .35s cubic-bezier(.4,0,.2,1)',
    });
    document.body.appendChild(toast);

    requestAnimationFrame(() => {
        toast.style.opacity   = '1';
        toast.style.transform = 'translateX(-50%) translateY(0)';
    });

    setTimeout(() => {
        toast.style.opacity   = '0';
        toast.style.transform = 'translateX(-50%) translateY(20px)';
        setTimeout(() => toast.remove(), 400);
    }, 4000);
}


// ═══════════════════════════════════════════════════════════════════════════
// UTILITY
// ═══════════════════════════════════════════════════════════════════════════
function delay(ms) { return new Promise(r => setTimeout(r, ms)); }