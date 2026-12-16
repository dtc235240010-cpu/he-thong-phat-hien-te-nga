(() => {
  const appShell = document.getElementById('appShell');
  const mainDashboard = document.getElementById('mainDashboard');
  const video = document.getElementById('cameraVideo');
  const remoteStreamImg = document.getElementById('remoteStreamImg');
  const poseCanvas = document.getElementById('poseCanvas');
  const poseCtx = poseCanvas.getContext('2d');
  const captureCanvas = document.getElementById('captureCanvas');
  const captureCtx = captureCanvas.getContext('2d', { willReadFrequently: false });

  const startButton = document.getElementById('startButton');
  const uploadButton = document.getElementById('uploadButton');
  const videoFileInput = document.getElementById('videoFileInput');
  const stopButton = document.getElementById('stopButton');
  const resetButton = document.getElementById('resetButton');
  const localCameraTools = document.getElementById('localCameraTools');
  const cameraSelect = document.getElementById('cameraSelect');
  const fpsSelect = document.getElementById('fpsSelect');

  // 1. Nút thu gọn bảng bên (Theater Mode) & nhãn chỉ số thu gọn
  const toggleSidebarBtn = document.getElementById('toggleSidebarBtn');
  const toggleSidebarLabel = document.getElementById('toggleSidebarLabel');
  const compactTelemetryPill = document.getElementById('compactTelemetryPill');
  const compactStatusLabel = document.getElementById('compactStatusLabel');
  const compactProbLabel = document.getElementById('compactProbLabel');

  // 2. Điều khiển 3 chế độ (Apple Segmented Slider) & Dải ô Camera từ xa
  const modeSwitcher = document.getElementById('modeSwitcher');
  const modeSliderThumb = document.getElementById('modeSliderThumb');
  const modeTabs = document.querySelectorAll('.mode-tab');
  const remoteStreamBar = document.getElementById('remoteStreamBar');
  const phonePublishFields = document.getElementById('phonePublishFields');
  const remoteGallerySection = document.getElementById('remoteGallerySection');
  const onlineStreamCount = document.getElementById('onlineStreamCount');
  const cameraTileStrip = document.getElementById('cameraTileStrip');
  const streamIdInput = document.getElementById('streamIdInput');
  const streamLabelInput = document.getElementById('streamLabelInput');
  const remoteStreamSelect = document.getElementById('remoteStreamSelect');
  const refreshStreamsBtn = document.getElementById('refreshStreamsBtn');

  // Modal thêm nhanh Camera RTSP
  const openAddRtspModalBtn = document.getElementById('openAddRtspModalBtn');
  const addRtspModal = document.getElementById('addRtspModal');
  const addRtspBackdrop = document.getElementById('addRtspBackdrop');
  const closeAddRtspBtn = document.getElementById('closeAddRtspBtn');
  const cancelAddRtspBtn = document.getElementById('cancelAddRtspBtn');
  const addRtspForm = document.getElementById('addRtspForm');
  const newRtspIdInput = document.getElementById('newRtspId');
  const newRtspLabelInput = document.getElementById('newRtspLabel');
  const newRtspUrlInput = document.getElementById('newRtspUrl');

  // Thanh điều khiển nổi trên khung camera
  const stageOverlayBar = document.getElementById('stageOverlayBar');
  const liveStreamBadge = document.getElementById('liveStreamBadge');
  const overlayStreamId = document.getElementById('overlayStreamId');
  const copyStreamIdBtn = document.getElementById('copyStreamIdBtn');
  const copyInputStreamIdBtn = document.getElementById('copyInputStreamIdBtn');
  const closeRemoteStageBtn = document.getElementById('closeRemoteStageBtn');
  const switchCameraBtn = document.getElementById('switchCameraBtn');
  const rotateStageBtn = document.getElementById('rotateStageBtn');
  const rotateBtnLabel = document.getElementById('rotateBtnLabel');

  // 3. Công tắc thông báo tách biệt: Âm báo, Zalo Bot & Gmail
  const soundToggle = document.getElementById('soundToggle');
  const zaloToggle = document.getElementById('zaloToggle');
  const emailToggle = document.getElementById('emailToggle');
  const recipientEmailInput = document.getElementById('recipientEmailInput');
  const testZaloButton = document.getElementById('testZaloButton');
  const testEmailButton = document.getElementById('testEmailButton');
  const zaloStatusBadge = document.getElementById('zaloStatusBadge');
  const zaloHintText = document.getElementById('zaloHintText');
  const emailStatusBadge = document.getElementById('emailStatusBadge');
  const emailHintText = document.getElementById('emailHintText');

  const placeholder = document.getElementById('cameraPlaceholder');
  const placeholderTitle = document.getElementById('placeholderTitle');
  const placeholderDesc = document.getElementById('placeholderDesc');
  const videoStage = document.getElementById('videoStage');
  const fallFlash = document.getElementById('fallFlash');
  const serverChip = document.getElementById('serverChip');
  const statusCard = document.getElementById('statusCard');
  const statusText = document.getElementById('statusText');
  const statusDescription = document.getElementById('statusDescription');
  const probabilityText = document.getElementById('probabilityText');
  const probabilityFill = document.getElementById('probabilityFill');
  const thresholdMark = document.getElementById('thresholdMark');
  const thresholdText = document.getElementById('thresholdText');
  const fallCount = document.getElementById('fallCount');
  const fpsValue = document.getElementById('fpsValue');
  const deviceText = document.getElementById('deviceText');
  const eventList = document.getElementById('eventList');
  const exportCsvButton = document.getElementById('exportCsvButton');
  const clearLogButton = document.getElementById('clearLogButton');
  const sessionLabel = document.getElementById('sessionLabel');
  const toastContainer = document.getElementById('toastContainer');

  // Lightbox Modal xem chi tiết ảnh té ngã
  const snapshotModal = document.getElementById('snapshotModal');
  const modalBackdrop = document.getElementById('modalBackdrop');
  const closeModalBtn = document.getElementById('closeModalBtn');
  const modalImage = document.getElementById('modalImage');
  const modalMetaGrid = document.getElementById('modalMetaGrid');

  // Hằng số cấu hình
  const DEFAULT_FPS_INTERVAL_MS = 50; // 20 FPS
  const REQUEST_TIMEOUT_MS = 8000;
  const DISPLAY_MAX_DIM = 720;
  const BEEP_COOLDOWN_MS = 1000;
  const RENDER_STALE_MS = 450;
  const REMOTE_POLL_MS = 6000;
  const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
  const STREAM_ID_REGEX = /^[a-zA-Z0-9_-]+$/;

  const STORAGE_KEY_EMAIL_ENABLED = 'fallguard_email_enabled';
  const STORAGE_KEY_ZALO_ENABLED = 'fallguard_zalo_enabled';
  const STORAGE_KEY_RECIPIENT = 'fallguard_email_recipient';
  const STORAGE_KEY_STREAM_ID = 'fallguard_stream_id';
  const STORAGE_KEY_STREAM_LABEL = 'fallguard_stream_label';
  const STORAGE_KEY_SIDEBAR_COLLAPSED = 'fallguard_sidebar_collapsed';

  const ICE_SERVERS = [{ urls: 'stun:stun.l.google.com:19302' }];

  const DEFAULT_CONNECTIONS = [
    [0, 1], [0, 2], [1, 3], [2, 4],
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16]
  ];

  let serverImgsz = 320;
  let serverEmailConfigured = false;
  let serverZaloConfigured = true;
  let stream = null;
  let videoObjectUrl = null;
  let appMode = 'local';   // local | phone | remote
  let mediaMode = 'idle';  // idle | camera | video | remote
  let currentFacingMode = 'environment';
  let useDeviceIdOverride = false;
  let isSwitchingCamera = false;
  let isStageLandscape = false;
  let usedNativeFullscreen = false;
  let isSidebarCollapsed = false;
  let currentVideoFileName = '';
  let running = false;
  let requestInFlight = false;
  let activeAbortController = null;
  let runGeneration = 0;

  // Dữ liệu dải ô camera từ xa & lịch sử xuất CSV
  let remoteStreamsCache = [];
  let activeViewingStreamId = '';
  let remotePollTimer = null;
  let fallHistoryRecords = [];

  // Kết nối WebRTC WHIP/WHEP, SSE & WakeLock
  let whipPc = null;
  let whipResourceUrl = '';
  let activeRtspStreamId = '';
  let whepPc = null;
  let whepResourceUrl = '';
  let sseSource = null;
  let wakeLockSentinel = null;

  let previousStatus = 'IDLE'; // IDLE | NORMAL | RESTING | SUSPECTED | FALL | NO_PERSON
  let activeFallTrackIds = new Set();
  let lastSentVideoTime = -1;
  let consecutiveErrors = 0;

  // Trạng thái vẽ khung xương bám sát thời gian thực
  let renderAnimId = null;
  let activeConnections = DEFAULT_CONNECTIONS;
  let poseTracksRender = new Map();
  let lastPoseUpdateAt = 0;

  let audioContext = null;
  let lastBeepTime = 0;
  let peakProbability = 0;
  let latestFallCount = 0;
  let videoEndLogged = false;
  let scheduleTimer = null;
  let isInitialVideoPlay = false;

  // Accessibility
  statusCard.removeAttribute('aria-live');
  statusCard.removeAttribute('aria-atomic');
  const statusTextContainer = statusText.parentElement;
  if (statusTextContainer) {
    statusTextContainer.setAttribute('aria-live', 'polite');
    statusTextContainer.setAttribute('aria-atomic', 'true');
  }

  const sessionId = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`);
  if (sessionLabel) {
    sessionLabel.textContent = `Phiên: ${sessionId.slice(0, 8)}`;
  }

  // ---------------------------------------------------------------------------
  // 0. THÔNG BÁO TOAST KIỂU iOS, THANH TRƯỢT APPLE & THU GỌN BẢNG BÊN
  // ---------------------------------------------------------------------------
  function showToast(message, type = 'info', duration = 2600) {
    if (!toastContainer || !message) return;
    const pill = document.createElement('div');
    pill.className = `toast-pill ${type === 'success' ? 'toast-success' : type === 'error' ? 'toast-error' : ''}`;
    pill.textContent = message;
    toastContainer.appendChild(pill);

    while (toastContainer.children.length > 3) {
      toastContainer.firstElementChild.remove();
    }

    window.setTimeout(() => {
      pill.classList.add('toast-out');
      window.setTimeout(() => pill.remove(), 260);
    }, duration);
  }

  function updateModeSlider(instant = false) {
    if (!modeSwitcher || !modeSliderThumb) return;
    const activeTab = modeSwitcher.querySelector('.mode-tab.active');
    if (!activeTab) return;

    if (instant) modeSliderThumb.style.transition = 'none';
    modeSliderThumb.style.width = `${activeTab.offsetWidth}px`;
    modeSliderThumb.style.transform = `translate3d(${activeTab.offsetLeft}px, 0, 0)`;

    if (instant) {
      modeSliderThumb.getBoundingClientRect();
      modeSliderThumb.style.transition = '';
    }
  }

  function initModeSliderObserver() {
    if (!modeSwitcher || !modeSliderThumb) return;
    if ('ResizeObserver' in window) {
      const ro = new ResizeObserver(() => updateModeSlider(true));
      ro.observe(modeSwitcher);
    }
    window.addEventListener('load', () => updateModeSlider(true));
    requestAnimationFrame(() => updateModeSlider(true));
  }

  function applySidebarCollapsedState(collapsed, announce = false) {
    isSidebarCollapsed = Boolean(collapsed);
    localStorage.setItem(STORAGE_KEY_SIDEBAR_COLLAPSED, isSidebarCollapsed ? '1' : '0');

    mainDashboard?.classList.toggle('sidebar-collapsed', isSidebarCollapsed);
    if (toggleSidebarBtn) {
      toggleSidebarBtn.setAttribute('aria-expanded', isSidebarCollapsed ? 'false' : 'true');
    }
    if (toggleSidebarLabel) {
      toggleSidebarLabel.textContent = isSidebarCollapsed ? 'Mở bảng bên' : 'Thu gọn bảng bên';
    }

    syncPhoneBroadcasterUI();
    requestAnimationFrame(() => updateModeSlider(true));
    if (video.videoWidth) setTimeout(resizeCanvases, 120);

    if (announce) {
      showToast(isSidebarCollapsed ? 'Đã mở rộng khung hình giám sát' : 'Đã hiện lại bảng thông tin bên phải');
    }
  }

  function syncCompactTelemetry(kind, title, probPct = null) {
    if (!compactTelemetryPill) return;
    compactTelemetryPill.classList.remove('is-normal', 'is-fall', 'is-suspected', 'is-resting');
    if (kind === 'NORMAL') compactTelemetryPill.classList.add('is-normal');
    else if (kind === 'FALL') compactTelemetryPill.classList.add('is-fall');
    else if (kind === 'SUSPECTED') compactTelemetryPill.classList.add('is-suspected');
    else if (kind === 'RESTING') compactTelemetryPill.classList.add('is-resting');

    if (compactStatusLabel) {
      compactStatusLabel.textContent =
        kind === 'FALL'
          ? 'TÉ NGÃ'
          : kind === 'NORMAL'
          ? 'AN TOÀN'
          : kind === 'RESTING'
          ? 'NGHỈ NGƠI'
          : title;
    }
    if (compactProbLabel && probPct !== null) {
      compactProbLabel.textContent = `${Number(probPct).toFixed(1)}%`;
    }
  }

  // ---------------------------------------------------------------------------
  // 1. QUẢN LÝ CẤU HÌNH HỆ THỐNG, ĐỔI CAMERA, XOAY NGANG & KÊNH ZALO / GMAIL
  // ---------------------------------------------------------------------------
  function formatDeviceLabel(device, backend) {
    if (!device) return 'Đang khởi tạo';
    const raw = String(device);
    if (raw.includes('(')) return raw.replace(/^CUDA/i, 'NVIDIA CUDA');
    const base = raw.toUpperCase().includes('CUDA') ? 'NVIDIA CUDA' : raw.toUpperCase();
    return backend ? `${base} (${backend})` : base;
  }

  function isMobileDevice() {
    const coarsePointer = window.matchMedia?.('(pointer: coarse)').matches;
    return /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent || '') || coarsePointer || window.innerWidth <= 768;
  }

  function getActiveRoomId() {
    const raw = (streamIdInput?.value || '').trim().replace(/[^a-zA-Z0-9_-]/g, '_');
    return raw || 'phone_cam';
  }

  function syncPhoneBroadcasterUI() {
    const isPhoneMode = (appMode === 'phone');
    const isRemoteMode = (appMode === 'remote');
    const isBroadcasting = isPhoneMode && running && mediaMode === 'camera';
    const isRemoteViewing = isRemoteMode && running && mediaMode === 'remote';
    const roomId = isRemoteViewing ? (activeViewingStreamId || getActiveRoomId()) : getActiveRoomId();

    if (overlayStreamId) {
      overlayStreamId.textContent = roomId;
    }

    if (appShell) {
      appShell.classList.toggle('mode-phone-view', isPhoneMode);
      appShell.classList.toggle('is-broadcasting', isBroadcasting);
    }
    document.body.classList.toggle('mode-phone-view', isPhoneMode);
    document.body.classList.toggle('is-broadcasting', isBroadcasting);

    const showCompactPill = isSidebarCollapsed && running;
    if (compactTelemetryPill) {
      compactTelemetryPill.hidden = !showCompactPill;
    }
    if (stageOverlayBar) {
      stageOverlayBar.hidden = !(
        running && (mediaMode === 'camera' || mediaMode === 'remote' || showCompactPill)
      );
    }
    if (liveStreamBadge) {
      liveStreamBadge.hidden = !(isBroadcasting || isRemoteViewing);
    }
    if (closeRemoteStageBtn) {
      closeRemoteStageBtn.hidden = !isRemoteViewing;
    }
    if (switchCameraBtn) {
      switchCameraBtn.hidden = !(running && mediaMode === 'camera');
    }

    const startLabel = startButton?.querySelector('.btn-label');
    if (startLabel && isPhoneMode) {
      if (isBroadcasting) {
        startLabel.textContent = isMobileDevice() ? 'Đang phát' : 'Đang phát WebRTC';
      } else {
        startLabel.textContent = isMobileDevice() ? 'Phát Camera' : 'Phát Camera lên Server';
      }
    }
  }

  function syncActualFacingMode(track) {
    const settings = track?.getSettings?.() || {};
    if (settings.facingMode === 'user' || settings.facingMode === 'environment') {
      currentFacingMode = settings.facingMode;
    } else if (track?.label) {
      if (/front|user|trước|selfie|facetime/i.test(track.label)) {
        currentFacingMode = 'user';
      } else if (/back|rear|environment|sau/i.test(track.label)) {
        currentFacingMode = 'environment';
      }
    }

    if (settings.deviceId && cameraSelect) {
      const matchedOpt = [...cameraSelect.options].find(o => o.value === settings.deviceId);
      if (matchedOpt) cameraSelect.value = settings.deviceId;
    }
  }

  function applyCameraMirrorState() {
    if (!videoStage) return;
    const shouldMirror = (mediaMode === 'camera' && currentFacingMode === 'user');
    videoStage.classList.toggle('is-mirrored', shouldMirror);
  }

  async function openCameraStream(targetFacing, forcedDeviceId = '') {
    const baseConstraints = appMode === 'phone'
      ? {
          width: { ideal: 960, max: 1280 },
          height: { ideal: 540, max: 720 },
          frameRate: { ideal: 30, max: 30 }
        }
      : {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 30, max: 30 }
        };

    if (forcedDeviceId) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { ...baseConstraints, deviceId: { exact: forcedDeviceId } },
          audio: false
        });
      } catch (_) {
        return navigator.mediaDevices.getUserMedia({
          video: { deviceId: { exact: forcedDeviceId } },
          audio: false
        });
      }
    }

    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { ...baseConstraints, facingMode: { exact: targetFacing } },
        audio: false
      });
    } catch (_) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { exact: targetFacing } },
          audio: false
        });
      } catch (__) {}
    }

    const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    const cams = devices.filter(d => d.kind === 'videoinput');
    const pattern = targetFacing === 'user'
      ? /front|user|trước|selfie|facing front|facetime/i
      : /back|rear|environment|sau|facing back/i;
    const matched = cams.find(c => pattern.test(c.label || ''));
    if (matched?.deviceId) {
      try {
        return await navigator.mediaDevices.getUserMedia({
          video: { ...baseConstraints, deviceId: { exact: matched.deviceId } },
          audio: false
        });
      } catch (_) {
        return navigator.mediaDevices.getUserMedia({
          video: { deviceId: { exact: matched.deviceId } },
          audio: false
        });
      }
    }

    if (cams.length > 1) {
      const currentId = cameraSelect?.value || '';
      const nextCam = cams.find(c => c.deviceId && c.deviceId !== currentId);
      if (nextCam?.deviceId) {
        return navigator.mediaDevices.getUserMedia({
          video: { deviceId: { exact: nextCam.deviceId } },
          audio: false
        });
      }
    }

    return navigator.mediaDevices.getUserMedia({
      video: { ...baseConstraints, facingMode: { ideal: targetFacing } },
      audio: false
    });
  }

  async function copyRoomIdToClipboard(btnEl) {
    if (!btnEl || btnEl.dataset.copying === '1') return;
    const roomId = activeViewingStreamId || getActiveRoomId();
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(roomId);
      } else {
        const tempInput = document.createElement('input');
        tempInput.value = roomId;
        document.body.appendChild(tempInput);
        tempInput.select();
        document.execCommand('copy');
        tempInput.remove();
      }
      const oldHtml = btnEl.innerHTML;
      btnEl.dataset.copying = '1';
      btnEl.innerHTML = '✓';
      showToast(`Đã sao chép mã phòng: ${roomId}`, 'success');
      setTimeout(() => {
        btnEl.innerHTML = oldHtml;
        delete btnEl.dataset.copying;
      }, 1400);
    } catch (_) {
      showToast('Không thể sao chép mã phòng', 'error');
    }
  }

  function getFullscreenElement() {
    return document.fullscreenElement || document.webkitFullscreenElement || null;
  }

  async function toggleLandscapeStage() {
    if (isStageLandscape) {
      exitLandscapeStage();
      return;
    }

    isStageLandscape = true;
    usedNativeFullscreen = false;

    if (rotateBtnLabel) rotateBtnLabel.textContent = 'Thu nhỏ';

    const requestFs = videoStage?.requestFullscreen || videoStage?.webkitRequestFullscreen;
    if (requestFs && !getFullscreenElement()) {
      try {
        await requestFs.call(videoStage);
        usedNativeFullscreen = true;

        if (isMobileDevice()) {
          if (screen.orientation?.lock) {
            try {
              await screen.orientation.lock('landscape');
              if (video.videoWidth) setTimeout(resizeCanvases, 220);
              return;
            } catch (_) {
              usedNativeFullscreen = false;
              const exitFs = document.exitFullscreen || document.webkitExitFullscreen;
              await exitFs?.call(document).catch?.(() => {});
            }
          } else {
            usedNativeFullscreen = false;
            const exitFs = document.exitFullscreen || document.webkitExitFullscreen;
            await exitFs?.call(document).catch?.(() => {});
          }
        } else {
          if (video.videoWidth) setTimeout(resizeCanvases, 150);
          return;
        }
      } catch (_) {
        usedNativeFullscreen = false;
      }
    }

    appShell?.classList.add('is-rotated-landscape');
    document.body.classList.add('is-rotated-landscape');
    if (video.videoWidth) setTimeout(resizeCanvases, 180);
  }

  function exitLandscapeStage() {
    if (!isStageLandscape && !getFullscreenElement()) return;
    isStageLandscape = false;
    const shouldExitFs = Boolean(getFullscreenElement());
    usedNativeFullscreen = false;

    appShell?.classList.remove('is-rotated-landscape');
    document.body.classList.remove('is-rotated-landscape');
    if (rotateBtnLabel) rotateBtnLabel.textContent = 'Xoay ngang';

    try {
      if (screen.orientation?.unlock) screen.orientation.unlock();
      if (shouldExitFs) {
        const exitFs = document.exitFullscreen || document.webkitExitFullscreen;
        exitFs?.call(document)?.catch?.(() => {});
      }
    } catch (_) {}

    if (video.videoWidth) setTimeout(resizeCanvases, 200);
  }

  async function requestWakeLock() {
    if (!('wakeLock' in navigator)) return;
    try {
      wakeLockSentinel = await navigator.wakeLock.request('screen');
      wakeLockSentinel.addEventListener('release', () => {
        wakeLockSentinel = null;
      });
    } catch (_) {}
  }

  function releaseWakeLock() {
    if (wakeLockSentinel) {
      try { wakeLockSentinel.release(); } catch (_) {}
      wakeLockSentinel = null;
    }
  }

  // Đồng bộ trạng thái 2 kênh thông báo độc lập: Zalo Bot & Gmail
  function syncNotificationChannelsUI(syncBackend = false) {
    const emailOn = Boolean(emailToggle?.checked);
    const zaloOn = Boolean(zaloToggle?.checked);

    localStorage.setItem(STORAGE_KEY_EMAIL_ENABLED, emailOn ? '1' : '0');
    localStorage.setItem(STORAGE_KEY_ZALO_ENABLED, zaloOn ? '1' : '0');

    if (emailStatusBadge) {
      emailStatusBadge.textContent = emailOn ? 'Đang bật' : 'Đang tắt';
      emailStatusBadge.classList.toggle('active', emailOn);
    }
    if (emailHintText) {
      emailHintText.innerHTML = emailOn
        ? 'Hệ thống sẽ tự động gửi ảnh bằng chứng qua Gmail ngay khi xác nhận té ngã.'
        : 'Bật công tắc <b>Gmail</b> để gửi báo cáo ảnh sự cố qua thư điện tử.';
    }

    if (zaloStatusBadge) {
      zaloStatusBadge.textContent = zaloOn ? 'Đang bật' : 'Đang tắt';
      zaloStatusBadge.classList.toggle('active', zaloOn);
    }
    if (zaloHintText) {
      zaloHintText.innerHTML = zaloOn
        ? 'Tự động đẩy tin nhắn kèm ảnh chụp tới danh sách người đăng ký Zalo Bot.'
        : 'Đang tạm tắt thông báo Zalo Bot. Bật công tắc <b>Zalo Bot</b> để nhận tin nhắn khẩn cấp.';
    }

    if (syncBackend) {
      syncServerAlertSettings();
    }
  }

  async function syncServerAlertSettings() {
    try {
      await fetch('/api/alert-settings/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({
          send_zalo: Boolean(zaloToggle?.checked),
          send_email: Boolean(emailToggle?.checked),
          recipient: recipientEmailInput?.value.trim() || ''
        })
      });
    } catch (_) {}
  }

  function initSettings() {
    const savedEmailEnabled = localStorage.getItem(STORAGE_KEY_EMAIL_ENABLED);
    const savedZaloEnabled = localStorage.getItem(STORAGE_KEY_ZALO_ENABLED);
    const savedRecipient = localStorage.getItem(STORAGE_KEY_RECIPIENT);
    const savedStreamId = localStorage.getItem(STORAGE_KEY_STREAM_ID);
    const savedStreamLabel = localStorage.getItem(STORAGE_KEY_STREAM_LABEL);
    const savedSidebarCollapsed = localStorage.getItem(STORAGE_KEY_SIDEBAR_COLLAPSED);

    if (emailToggle && savedEmailEnabled === '1') emailToggle.checked = true;
    if (zaloToggle && savedZaloEnabled !== null) zaloToggle.checked = (savedZaloEnabled === '1');
    if (savedRecipient && recipientEmailInput) recipientEmailInput.value = savedRecipient;
    if (savedStreamId && streamIdInput) streamIdInput.value = savedStreamId;
    if (savedStreamLabel && streamLabelInput) streamLabelInput.value = savedStreamLabel;

    syncNotificationChannelsUI(false);

    if (savedSidebarCollapsed === '1' && window.innerWidth > 1060) {
      applySidebarCollapsedState(true, false);
    }

    const params = new URLSearchParams(window.location.search);
    const urlMode = params.get('mode');
    const urlStream = params.get('stream');
    if (urlStream) {
      if (streamIdInput) streamIdInput.value = urlStream;
      if (remoteStreamSelect) {
        remoteStreamSelect.innerHTML = `<option value="${escapeHtml(urlStream)}">${escapeHtml(urlStream)}</option>`;
        remoteStreamSelect.value = urlStream;
      }
    }

    if (urlMode && ['local', 'phone', 'remote'].includes(urlMode)) {
      switchAppMode(urlMode);
    } else if (isMobileDevice()) {
      switchAppMode('phone');
    } else {
      updateModeSlider(true);
    }

    fetch('/status/', { cache: 'no-store' })
      .then(res => res.json())
      .then(info => {
        serverEmailConfigured = Boolean(info.email_configured);
        if (typeof info.zalo_configured === 'boolean') {
          serverZaloConfigured = info.zalo_configured;
        }
        if (typeof info.send_zalo === 'boolean' && zaloToggle) {
          zaloToggle.checked = info.send_zalo;
        }
        if (typeof info.send_email === 'boolean' && emailToggle) {
          emailToggle.checked = info.send_email;
        }
        if (recipientEmailInput && info.default_email) {
          recipientEmailInput.value = info.default_email;
          localStorage.setItem(STORAGE_KEY_RECIPIENT, info.default_email);
        }
        syncNotificationChannelsUI(false);

        if (info.threshold) {
          thresholdText.textContent = `${Number(info.threshold).toFixed(2)}%`;
          thresholdMark.style.left = `${Number(info.threshold)}%`;
        }
        if (info.imgsz && Number(info.imgsz) >= 160) {
          serverImgsz = Number(info.imgsz);
          if (video.videoWidth) resizeCanvases();
        }
        if (info.device) {
          deviceText.textContent = formatDeviceLabel(info.device, info.pose_backend);
        }
        if (info.model_loaded) {
          setServerState('ready', 'Hệ thống sẵn sàng');
        } else if (info.load_error) {
          setServerState('error', 'Lỗi nạp mô hình');
          addEvent(`Lỗi nạp mô hình AI: ${info.load_error}`, 'fall');
        }
      })
      .catch(() => {
        setServerState('error', 'Mất kết nối máy chủ');
      });
  }

  toggleSidebarBtn?.addEventListener('click', () => {
    applySidebarCollapsedState(!isSidebarCollapsed, true);
  });

  zaloToggle?.addEventListener('change', () => {
    syncNotificationChannelsUI(true);
    const msg = zaloToggle.checked ? 'Đã BẬT cảnh báo qua Zalo Bot.' : 'Đã TẮT cảnh báo qua Zalo Bot.';
    addEvent(msg, 'normal');
    showToast(msg, zaloToggle.checked ? 'success' : 'info');
  });

  emailToggle?.addEventListener('change', () => {
    syncNotificationChannelsUI(true);
    const msg = emailToggle.checked
      ? `Đã BẬT cảnh báo qua Gmail (${recipientEmailInput.value.trim() || 'chưa nhập địa chỉ'}).`
      : 'Đã TẮT chế độ cảnh báo qua Gmail.';
    addEvent(msg, 'normal');
    showToast(emailToggle.checked ? 'Đã bật cảnh báo Gmail' : 'Đã tắt cảnh báo Gmail', emailToggle.checked ? 'success' : 'info');
  });

  let recipientSyncTimer = null;
  recipientEmailInput?.addEventListener('input', () => {
    localStorage.setItem(STORAGE_KEY_RECIPIENT, recipientEmailInput.value.trim());
    clearTimeout(recipientSyncTimer);
    recipientSyncTimer = setTimeout(syncServerAlertSettings, 600);
  });

  streamIdInput?.addEventListener('input', () => {
    const cleanId = getActiveRoomId();
    localStorage.setItem(STORAGE_KEY_STREAM_ID, cleanId);
    if (overlayStreamId) overlayStreamId.textContent = cleanId;
  });

  streamLabelInput?.addEventListener('input', () => {
    localStorage.setItem(STORAGE_KEY_STREAM_LABEL, streamLabelInput.value.trim());
  });

  copyStreamIdBtn?.addEventListener('click', () => copyRoomIdToClipboard(copyStreamIdBtn));
  copyInputStreamIdBtn?.addEventListener('click', () => copyRoomIdToClipboard(copyInputStreamIdBtn));
  rotateStageBtn?.addEventListener('click', toggleLandscapeStage);

  closeRemoteStageBtn?.addEventListener('click', () => {
    closeRemoteViewerToGallery();
  });

  switchCameraBtn?.addEventListener('click', async () => {
    if (mediaMode !== 'camera' || isSwitchingCamera) return;
    isSwitchingCamera = true;
    switchCameraBtn.disabled = true;

    try {
      useDeviceIdOverride = false;
      const nextFacing = (currentFacingMode === 'environment') ? 'user' : 'environment';

      if (appMode === 'phone' && whipPc) {
        await switchPhoneWebRtcTrack(nextFacing);
        return;
      }

      currentFacingMode = nextFacing;
      await startCamera(true);
    } finally {
      isSwitchingCamera = false;
      switchCameraBtn.disabled = false;
    }
  });

  async function triggerNotificationAlert({
    timestamp,
    probability,
    sourceType,
    videoName,
    videoTime,
    snapshotDataUrl,
    sendEmail = false,
    sendZalo = false,
    isTest = false,
    emailBadgeEl = null,
    zaloBadgeEl = null
  }) {
    const recipient = recipientEmailInput?.value.trim() || '';
    if (sendEmail && (!recipient || !EMAIL_REGEX.test(recipient))) {
      if (isTest) {
        addEvent('Vui lòng nhập đúng định dạng địa chỉ Gmail nhận cảnh báo.', 'fall');
        showToast('Địa chỉ Gmail chưa hợp lệ', 'error');
      }
      if (emailBadgeEl) emailBadgeEl.textContent = 'Gmail không hợp lệ';
      sendEmail = false;
    }

    if (!sendEmail && !sendZalo) return;

    const channel = sendEmail && sendZalo ? 'both' : sendZalo ? 'zalo' : 'email';

    try {
      const response = await fetch('/api/send-alert/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({
          session_id: sessionId,
          recipient,
          timestamp,
          probability,
          source_type: sourceType,
          video_name: videoName,
          video_time: videoTime,
          snapshot: snapshotDataUrl,
          send_email: sendEmail,
          send_zalo: sendZalo,
          channel,
          is_test: isTest
        })
      });

      const res = await response.json();
      if (!response.ok || !res.ok) {
        throw new Error(res.error || 'Không thể gửi thông báo cảnh báo.');
      }

      if (isTest) {
        if (channel === 'zalo') {
          addEvent('Đã gửi tin nhắn kiểm tra qua Zalo Bot.', 'normal');
          showToast('Đã gửi thử cảnh báo qua Zalo Bot', 'success');
        } else {
          addEvent(`Đã gửi email kiểm tra tới ${recipient}.`, 'normal');
          showToast(`Đã gửi thử Gmail tới ${recipient}`, 'success');
        }
      } else {
        const skippedList = Array.isArray(res.skipped_channels) ? res.skipped_channels : [];
        const emailSkipped = Boolean(res.skipped) || skippedList.some(c => String(c).startsWith('email'));
        const zaloSkipped = Boolean(res.skipped) || skippedList.some(c => String(c).startsWith('zalo'));

        if (emailBadgeEl) {
          emailBadgeEl.textContent = emailSkipped ? 'Gmail (đã gửi trước đó)' : '✓ Đã gửi Gmail';
        }
        if (zaloBadgeEl) {
          zaloBadgeEl.textContent = zaloSkipped ? 'Zalo (đã gửi trước đó)' : '✓ Đã gửi Zalo';
        }
      }
    } catch (error) {
      if (isTest) {
        addEvent(`Lỗi gửi cảnh báo (${channel.toUpperCase()}): ${error.message}`, 'fall');
        showToast(error.message, 'error');
      } else {
        if (emailBadgeEl) emailBadgeEl.textContent = 'Lỗi gửi Gmail';
        if (zaloBadgeEl) zaloBadgeEl.textContent = 'Lỗi gửi Zalo';
      }
    }
  }

  function buildTestAlertPayload() {
    const nowStr = new Date().toLocaleString('vi-VN', { hour12: false });
    const cameraLabel =
      mediaMode === 'remote'
        ? (activeViewingStreamId || 'Camera từ xa')
        : (cameraSelect.options[cameraSelect.selectedIndex]?.text || 'Camera mặc định');
    const hasActiveImage =
      (video.readyState >= 2 && video.videoWidth > 0 && !video.hidden) ||
      (mediaMode === 'remote' && remoteStreamImg.complete && remoteStreamImg.naturalWidth > 0);

    return {
      timestamp: nowStr,
      probability: 95.0,
      sourceType: mediaMode === 'video' ? 'video' : 'camera',
      videoName: mediaMode === 'video' ? currentVideoFileName : cameraLabel,
      videoTime: mediaMode === 'video' ? formatDuration(video.currentTime) : '',
      snapshotDataUrl: hasActiveImage ? captureCompositeSnapshot() : ''
    };
  }

  testZaloButton?.addEventListener('click', async () => {
    testZaloButton.disabled = true;
    const originalLabel = testZaloButton.textContent;
    testZaloButton.textContent = 'Đang gửi...';

    await triggerNotificationAlert({
      ...buildTestAlertPayload(),
      sendZalo: true,
      sendEmail: false,
      isTest: true
    });

    testZaloButton.disabled = false;
    testZaloButton.textContent = originalLabel;
  });

  testEmailButton?.addEventListener('click', async () => {
    testEmailButton.disabled = true;
    const originalLabel = testEmailButton.textContent;
    testEmailButton.textContent = 'Đang gửi...';

    await triggerNotificationAlert({
      ...buildTestAlertPayload(),
      sendZalo: false,
      sendEmail: true,
      isTest: true
    });

    testEmailButton.disabled = false;
    testEmailButton.textContent = originalLabel;
  });

  // ---------------------------------------------------------------------------
  // 2. CHỤP ẢNH BẰNG CHỨNG, LIGHTBOX & XUẤT BÁO CÁO CSV
  // ---------------------------------------------------------------------------
  function captureCompositeSnapshot() {
    const width = poseCanvas.width || 640;
    const height = poseCanvas.height || 480;
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = width;
    tempCanvas.height = height;
    const ctx = tempCanvas.getContext('2d');

    if (video.readyState >= 2 && video.videoWidth > 0 && !video.hidden) {
      ctx.drawImage(video, 0, 0, width, height);
      ctx.drawImage(poseCanvas, 0, 0, width, height);
    } else if (mediaMode === 'remote' && remoteStreamImg.complete && remoteStreamImg.naturalWidth > 0) {
      ctx.drawImage(remoteStreamImg, 0, 0, width, height);
    } else {
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, width, height);
      ctx.drawImage(poseCanvas, 0, 0, width, height);
    }

    const stamp = new Date().toLocaleString('vi-VN', { hour12: false });
    const sourceLabel = mediaMode === 'video' && currentVideoFileName
      ? `${stamp} | ${currentVideoFileName} (${formatDuration(video.currentTime)})`
      : mediaMode === 'remote'
      ? `${stamp} | Giám sát ${activeViewingStreamId || 'WebRTC'}`
      : `${stamp} | Camera Live`;

    const barHeight = Math.max(24, Math.round(height * 0.055));
    ctx.fillStyle = 'rgba(5, 7, 12, 0.74)';
    ctx.fillRect(0, height - barHeight, width, barHeight);
    ctx.fillStyle = '#f8fafc';
    ctx.font = `600 ${Math.max(11, Math.round(barHeight * 0.48))}px "Plus Jakarta Sans", sans-serif`;
    ctx.fillText(sourceLabel, 10, height - Math.round(barHeight * 0.3));

    return tempCanvas.toDataURL('image/jpeg', 0.85);
  }

  function openSnapshotModal(record) {
    if (record.snapshot) {
      modalImage.src = record.snapshot;
      modalImage.hidden = false;
    } else {
      modalImage.removeAttribute('src');
      modalImage.hidden = true;
    }

    const metaItems = [
      { label: 'Thời gian ghi nhận', value: record.fullTimestamp },
      { label: 'Xác suất té ngã', value: `${record.probability.toFixed(1)}%` },
      { label: 'Nguồn giám sát', value: record.sourceType === 'video' ? 'Tệp Video' : 'Camera trực tiếp' }
    ];

    if (record.trackIds && record.trackIds.length > 0) {
      metaItems.push({ label: 'Đối tượng (Track ID)', value: record.trackIds.map(id => `#${id}`).join(', ') });
    }
    if (Number.isFinite(record.torsoAngle)) {
      metaItems.push({ label: 'Góc nghiêng thân', value: `${record.torsoAngle.toFixed(1)}°` });
    }
    if (Number.isFinite(record.angVel)) {
      metaItems.push({ label: 'Vận tốc gập thân', value: `${record.angVel.toFixed(1)} °/s` });
    }
    if (record.sourceType === 'video') {
      metaItems.push({ label: 'Tên tệp Video', value: record.videoName || 'Không xác định' });
      metaItems.push({ label: 'Mốc thời gian Video', value: record.videoTime || '00:00' });
    } else {
      metaItems.push({ label: 'Thiết bị / Phòng', value: record.videoName || 'Camera mặc định' });
    }

    modalMetaGrid.innerHTML = metaItems.map(item => `
      <div class="snapshot-meta-box">
        <small>${escapeHtml(item.label)}</small>
        <strong>${escapeHtml(item.value)}</strong>
      </div>
    `).join('');

    snapshotModal.hidden = false;
  }

  function closeSnapshotModal() {
    snapshotModal.hidden = true;
    modalImage.removeAttribute('src');
  }

  function exportFallHistoryToCsv() {
    if (fallHistoryRecords.length === 0) {
      showToast('Chưa có dữ liệu sự cố té ngã để xuất', 'info');
      return;
    }

    const escapeCsv = val => `"${String(val ?? '').replace(/"/g, '""')}"`;
    const headers = [
      'STT',
      'Thời gian',
      'Xác suất té ngã (%)',
      'Góc thân (độ)',
      'Vận tốc gập (độ/s)',
      'Nguồn giám sát',
      'Tên camera / Video',
      'Mốc thời gian Video',
      'Track ID',
      'Kênh cảnh báo'
    ];

    const rows = fallHistoryRecords.map((rec, idx) => [
      idx + 1,
      rec.fullTimestamp,
      rec.probability.toFixed(1),
      Number.isFinite(rec.torsoAngle) ? rec.torsoAngle.toFixed(1) : '',
      Number.isFinite(rec.angVel) ? rec.angVel.toFixed(1) : '',
      rec.sourceType === 'video' ? 'Tệp Video' : 'Camera trực tiếp',
      rec.videoName || '',
      rec.videoTime || '',
      (rec.trackIds || []).join('; '),
      rec.channelsSummary || 'Chỉ ghi nhận cục bộ'
    ]);

    const csvContent = '\uFEFF' + [headers, ...rows].map(r => r.map(escapeCsv).join(',')).join('\r\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const dateStamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    link.href = url;
    link.download = `bao-cao-te-nga-${dateStamp}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showToast(`Đã xuất ${fallHistoryRecords.length} bản ghi ra tệp CSV`, 'success');
  }

  exportCsvButton?.addEventListener('click', exportFallHistoryToCsv);
  closeModalBtn?.addEventListener('click', closeSnapshotModal);
  modalBackdrop?.addEventListener('click', closeSnapshotModal);

  // ---------------------------------------------------------------------------
  // 3. DẢI Ô CAMERA TRỰC TUYẾN, THÊM/XÓA RTSP BỀN VỮNG & CHUYỂN ĐỔI 3 CHẾ ĐỘ
  // ---------------------------------------------------------------------------
  function openAddRtspModal() {
    if (!addRtspModal) return;
    addRtspForm?.reset();
    addRtspModal.hidden = false;
    setTimeout(() => newRtspIdInput?.focus(), 60);
  }

  function closeAddRtspModal() {
    if (addRtspModal) addRtspModal.hidden = true;
  }

  openAddRtspModalBtn?.addEventListener('click', openAddRtspModal);
  closeAddRtspBtn?.addEventListener('click', closeAddRtspModal);
  cancelAddRtspBtn?.addEventListener('click', closeAddRtspModal);
  addRtspBackdrop?.addEventListener('click', closeAddRtspModal);

  addRtspForm?.addEventListener('submit', async event => {
    event.preventDefault();
    const streamId = (newRtspIdInput?.value || '').trim();
    const label = (newRtspLabelInput?.value || '').trim();
    const rtspUrl = (newRtspUrlInput?.value || '').trim();

    if (!STREAM_ID_REGEX.test(streamId)) {
      showToast('Mã luồng chỉ được gồm chữ không dấu, số, _ hoặc -', 'error');
      newRtspIdInput?.focus();
      return;
    }

    const submitBtn = addRtspForm.querySelector('button[type="submit"]');
    if (submitBtn) submitBtn.disabled = true;

    try {
      const res = await fetch('/api/streams/rtsp/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({
          stream_id: streamId,
          label: label || streamId,
          rtsp_url: rtspUrl,
          fps: 20,
          persist: true
        })
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || 'Không thể kết nối luồng RTSP.');
      }

      closeAddRtspModal();
      const modeNote = data.webrtc_ready ? 'WebRTC 30 FPS' : 'MJPEG dự phòng';
      showToast(`Đã lưu "${label || streamId}" (${modeNote})`, 'success', 3200);
      addEvent(`Đã kết nối & lưu camera RTSP: ${label || streamId} (${modeNote}).`, 'normal');
      await refreshAvailableStreams(false);
    } catch (error) {
      showToast(error.message, 'error');
    } finally {
      if (submitBtn) submitBtn.disabled = false;
    }
  });

  async function deleteSavedRtspCamera(streamId, label) {
    if (!window.confirm(`Gỡ bỏ camera "${label || streamId}" khỏi hệ thống?`)) return;
    try {
      const res = await fetch('/api/streams/rtsp/', {
        method: 'DELETE',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({ stream_id: streamId })
      });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || 'Không thể gỡ camera.');
      }

      if (activeViewingStreamId === streamId) {
        closeRemoteViewerToGallery();
      }
      showToast(`Đã gỡ camera "${label || streamId}"`, 'info');
      addEvent(`Đã gỡ camera RTSP: ${label || streamId} (${streamId}).`, 'normal');
      await refreshAvailableStreams(false);
    } catch (error) {
      showToast(error.message, 'error');
    }
  }

  function renderCameraTileStrip(streams) {
    if (!cameraTileStrip) return;
    remoteStreamsCache = streams;

    const onlineCount = streams.filter(s => s.online).length;
    if (onlineStreamCount) {
      onlineStreamCount.textContent = `${onlineCount}/${streams.length} camera trực tuyến`;
    }

    cameraTileStrip.innerHTML = '';

    if (streams.length === 0) {
      cameraTileStrip.innerHTML = `
        <div class="camera-tile-empty">
          <strong>Chưa có camera nào trực tuyến</strong>
          <span>Hãy bật tab <b>Phát Camera Điện thoại</b> hoặc bấm <b>+ Thêm RTSP</b> để kết nối camera IP.</span>
        </div>`;
      return;
    }

    streams.forEach(item => {
      const isSelected = (activeViewingStreamId === item.stream_id && running && mediaMode === 'remote');
      const kind = (item.source_kind || '').toLowerCase() === 'rtsp' ? 'rtsp' : 'phone';
      const kindLabel = kind === 'rtsp' ? 'Camera RTSP' : 'Điện thoại';
      const streamStatus = String(item.status || '').toUpperCase();
      const isAlertFall = item.online && streamStatus === 'FALL';
      const isAlertSuspected = item.online && streamStatus === 'SUSPECTED';

      const statusTextLabel = !item.online
        ? 'Chờ tín hiệu'
        : isAlertFall
        ? 'Cảnh báo té ngã!'
        : isAlertSuspected
        ? 'Đang xác minh...'
        : 'Trực tuyến';

      const statusClass = !item.online
        ? ' offline'
        : isAlertFall
        ? ' alert-fall'
        : isAlertSuspected
        ? ' alert-suspected'
        : '';

      const tile = document.createElement('div');
      tile.className =
        `camera-tile${isSelected ? ' active' : ''}${item.online ? '' : ' is-offline'}` +
        `${isAlertFall ? ' is-alert-fall' : isAlertSuspected ? ' is-alert-suspected' : ''}`;
      tile.setAttribute('role', 'option');
      tile.setAttribute('tabindex', '0');
      tile.setAttribute('aria-selected', isSelected ? 'true' : 'false');
      tile.dataset.streamId = item.stream_id;

      const deleteBtnHtml = item.persistent
        ? `<button type="button" class="tile-delete-btn" title="Gỡ camera khỏi hệ thống" aria-label="Gỡ camera ${escapeHtml(item.label || item.stream_id)}">✕</button>`
        : '';

      tile.innerHTML = `
        <div class="camera-tile-top">
          <span class="tile-kind-tag ${kind}">${kindLabel}</span>
          <div class="camera-tile-top-right">
            <span class="tile-status-dot${statusClass}">${statusTextLabel}</span>
            ${deleteBtnHtml}
          </div>
        </div>
        <div class="camera-tile-name" title="${escapeHtml(item.label || item.stream_id)}">
          ${escapeHtml(item.label || item.stream_id)}
        </div>
        <div class="camera-tile-meta">
          <span class="camera-tile-id">${escapeHtml(item.stream_id)}</span>
          <span class="camera-tile-cta">${isSelected ? 'Đang xem' : 'Bấm để xem →'}</span>
        </div>
      `;

      const openTile = () => {
        if (remoteStreamSelect) {
          if (![...remoteStreamSelect.options].some(o => o.value === item.stream_id)) {
            const opt = document.createElement('option');
            opt.value = item.stream_id;
            opt.textContent = item.label || item.stream_id;
            remoteStreamSelect.appendChild(opt);
          }
          remoteStreamSelect.value = item.stream_id;
        }
        startRemoteViewer(item.stream_id);
      };

      tile.addEventListener('click', openTile);
      tile.addEventListener('keydown', e => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          openTile();
        }
      });

      const delBtn = tile.querySelector('.tile-delete-btn');
      if (delBtn) {
        delBtn.addEventListener('click', e => {
          e.stopPropagation();
          deleteSavedRtspCamera(item.stream_id, item.label);
        });
      }

      cameraTileStrip.appendChild(tile);
    });
  }

  function startRemoteStreamPolling() {
    stopRemoteStreamPolling();
    remotePollTimer = window.setInterval(() => {
      if (appMode === 'remote' && !document.hidden) {
        refreshAvailableStreams(false);
      }
    }, REMOTE_POLL_MS);
  }

  function stopRemoteStreamPolling() {
    if (remotePollTimer !== null) {
      window.clearInterval(remotePollTimer);
      remotePollTimer = null;
    }
  }

  function closeRemoteViewerToGallery() {
    stopCurrentMedia(true);
    activeViewingStreamId = '';
    if (appMode === 'remote' && videoStage) {
      videoStage.hidden = true;
    }
    renderCameraTileStrip(remoteStreamsCache);
  }

  function getCookie(name) {
    const entry = document.cookie.split(';').map(v => v.trim()).find(v => v.startsWith(`${name}=`));
    return entry ? decodeURIComponent(entry.split('=').slice(1).join('=')) : '';
  }

  function setServerState(kind, text) {
    if (!serverChip) return;
    serverChip.classList.remove('ready', 'error');
    if (kind) serverChip.classList.add(kind);
    const label = serverChip.querySelector('b');
    if (label) label.textContent = text;
  }

  function unlockAudio() {
    try {
      audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
      if (audioContext.state === 'suspended') {
        audioContext.resume().catch(() => {});
      }
    } catch (_) {}
  }

  function abortCurrentRequest() {
    runGeneration += 1;
    if (activeAbortController) {
      try { activeAbortController.abort(); } catch (_) {}
      activeAbortController = null;
    }
    requestInFlight = false;
  }

  function clearPoseRenderState() {
    poseTracksRender.clear();
    lastPoseUpdateAt = 0;
    poseCtx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);
  }

  function waitForIceGatheringComplete(pc, timeoutMs = 1500) {
    if (pc.iceGatheringState === 'complete') return Promise.resolve();
    return new Promise(resolve => {
      const timer = window.setTimeout(() => {
        pc.removeEventListener('icegatheringstatechange', onStateChange);
        resolve();
      }, timeoutMs);
      function onStateChange() {
        if (pc.iceGatheringState === 'complete') {
          window.clearTimeout(timer);
          pc.removeEventListener('icegatheringstatechange', onStateChange);
          resolve();
        }
      }
      pc.addEventListener('icegatheringstatechange', onStateChange);
    });
  }

  async function negotiateWhipWhep(endpointUrl, pc) {
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    await waitForIceGatheringComplete(pc, 1500);

    const res = await fetch(endpointUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/sdp' },
      body: pc.localDescription.sdp
    });
    if (!res.ok) {
      const errText = await res.text().catch(() => '');
      throw new Error(`WebRTC HTTP ${res.status}${errText ? `: ${errText.slice(0, 60)}` : ''}`);
    }

    const answerSdp = await res.text();
    await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });

    const rawLoc = res.headers.get('Location') || '';
    if (!rawLoc) return '';
    if (rawLoc.startsWith('http://') || rawLoc.startsWith('https://')) return rawLoc;
    return rawLoc.startsWith('/webrtc/')
      ? rawLoc
      : `/webrtc${rawLoc.startsWith('/') ? '' : '/'}${rawLoc}`;
  }

  function cleanupWebRtcConnections() {
    if (whipResourceUrl) {
      fetch(whipResourceUrl, { method: 'DELETE', keepalive: true }).catch(() => {});
      whipResourceUrl = '';
    }
    if (whipPc) {
      try { whipPc.close(); } catch (_) {}
      whipPc = null;
    }
    if (whepResourceUrl) {
      fetch(whepResourceUrl, { method: 'DELETE', keepalive: true }).catch(() => {});
      whepResourceUrl = '';
    }
    if (whepPc) {
      try { whepPc.close(); } catch (_) {}
      whepPc = null;
    }
    if (activeRtspStreamId) {
      const sidToStop = activeRtspStreamId;
      activeRtspStreamId = '';
      fetch('/api/streams/rtsp/', {
        method: 'DELETE',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({ stream_id: sidToStop }),
        keepalive: true
      }).catch(() => {});
    }
  }

  async function refreshAvailableStreams(manualTrigger = false) {
    try {
      const res = await fetch('/api/streams/', { cache: 'no-store' });
      const data = await res.json();
      if (!data.ok || !Array.isArray(data.streams)) return;

      if (remoteStreamSelect) {
        const currentVal = activeViewingStreamId || remoteStreamSelect.value || getActiveRoomId();
        remoteStreamSelect.innerHTML = '';

        if (data.streams.length === 0) {
          remoteStreamSelect.innerHTML = `<option value="${escapeHtml(currentVal)}">${escapeHtml(currentVal)} (Chờ tín hiệu)</option>`;
        } else {
          data.streams.forEach(item => {
            const opt = document.createElement('option');
            opt.value = item.stream_id;
            const statusDot = item.online ? '● Online' : '○ Chờ tín hiệu';
            opt.textContent = `${item.label} (${item.stream_id}) [${statusDot}]`;
            if (item.stream_id === currentVal) opt.selected = true;
            remoteStreamSelect.appendChild(opt);
          });
        }
      }

      renderCameraTileStrip(data.streams);
      if (manualTrigger) {
        showToast(`Đã cập nhật ${data.streams.length} luồng camera`, 'info', 1800);
      }
    } catch (_) {
      if (manualTrigger) showToast('Không tải được danh sách camera', 'error');
    }
  }

  function switchAppMode(newMode) {
    if (!['local', 'phone', 'remote'].includes(newMode)) return;
    stopCurrentMedia(false);
    stopRemoteStreamPolling();

    appMode = newMode;
    activeViewingStreamId = '';
    useDeviceIdOverride = false;
    currentFacingMode = (newMode === 'phone') ? 'environment' : 'user';

    modeTabs.forEach(tab => {
      const isSelected = tab.dataset.mode === newMode;
      tab.classList.toggle('active', isSelected);
      tab.setAttribute('aria-selected', isSelected ? 'true' : 'false');
    });

    requestAnimationFrame(() => updateModeSlider(false));

    const startLabel = startButton.querySelector('.btn-label');

    if (newMode === 'local') {
      if (localCameraTools) localCameraTools.hidden = false;
      if (remoteStreamBar) remoteStreamBar.hidden = true;
      if (phonePublishFields) phonePublishFields.hidden = true;
      if (remoteGallerySection) remoteGallerySection.hidden = true;
      if (videoStage) videoStage.hidden = false;
      uploadButton.hidden = false;
      if (startLabel) startLabel.textContent = 'Bật camera';
      if (placeholderTitle) placeholderTitle.textContent = 'Chưa kết nối nguồn hình ảnh';
      if (placeholderDesc) {
        placeholderDesc.innerHTML = 'Nhấn <b>Bật camera</b> để giám sát trực tiếp hoặc <b>Tải video lên</b> từ thiết bị của bạn.';
      }
    } else if (newMode === 'phone') {
      if (localCameraTools) localCameraTools.hidden = false;
      if (remoteStreamBar) remoteStreamBar.hidden = false;
      if (phonePublishFields) phonePublishFields.hidden = false;
      if (remoteGallerySection) remoteGallerySection.hidden = true;
      if (videoStage) videoStage.hidden = false;
      uploadButton.hidden = true;
      if (startLabel) startLabel.textContent = isMobileDevice() ? 'Phát Camera' : 'Phát Camera lên Server';
      if (placeholderTitle) placeholderTitle.textContent = 'Camera Điện Thoại WebRTC 30 FPS';
      if (placeholderDesc) {
        placeholderDesc.innerHTML = 'Đặt <b>Mã phòng</b> phía trên rồi bấm <b>Phát Camera</b> để truyền luồng H.264 siêu mượt.';
      }
    } else {
      if (localCameraTools) localCameraTools.hidden = true;
      if (remoteStreamBar) remoteStreamBar.hidden = false;
      if (phonePublishFields) phonePublishFields.hidden = true;
      if (remoteGallerySection) remoteGallerySection.hidden = false;
      if (videoStage) videoStage.hidden = true;
      uploadButton.hidden = true;
      if (startLabel) startLabel.textContent = 'Xem màn hình';
      if (placeholderTitle) placeholderTitle.textContent = 'Xem Giám Sát WebRTC Thời Gian Thực';
      if (placeholderDesc) {
        placeholderDesc.innerHTML = 'Chọn một ô camera trong danh sách phía trên để mở màn hình trực tiếp.';
      }
      refreshAvailableStreams(false);
      startRemoteStreamPolling();
    }

    syncPhoneBroadcasterUI();
  }

  async function listCameras() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameras = devices.filter(d => d.kind === 'videoinput');
    const selected = cameraSelect.value;
    cameraSelect.innerHTML = cameras.length ? '' : '<option value="">Camera mặc định</option>';
    cameras.forEach((camera, index) => {
      const option = document.createElement('option');
      option.value = camera.deviceId;
      option.textContent = camera.label || `Camera ${index + 1}`;
      if (camera.deviceId === selected) option.selected = true;
      cameraSelect.appendChild(option);
    });
  }

  // Phát luồng H.264 30 FPS qua WebRTC WHIP từ điện thoại
  async function startPhoneWebRTC() {
    unlockAudio();
    if (!navigator.mediaDevices?.getUserMedia || !window.RTCPeerConnection) {
      addEvent('Trình duyệt không hỗ trợ WebRTC / getUserMedia (yêu cầu HTTPS).', 'fall');
      return;
    }

    startButton.disabled = true;
    startButton.classList.add('is-loading');
    uploadButton.disabled = true;

    try {
      stopCurrentMedia(false);
      await resetSession(true);
      const currentGen = runGeneration;

      const roomId = getActiveRoomId();
      const cleanLabel = (streamLabelInput?.value.trim() || `Điện thoại (${roomId})`);
      const targetAiFps = Math.max(
        4,
        Math.min(30, Math.round(1000 / Number(fpsSelect.value || DEFAULT_FPS_INTERVAL_MS)))
      );

      const localStream = await openCameraStream(
        currentFacingMode,
        useDeviceIdOverride ? cameraSelect.value : ''
      );
      if (currentGen !== runGeneration) {
        localStream.getTracks().forEach(t => t.stop());
        return;
      }
      stream = localStream;

      video.hidden = false;
      if (remoteStreamImg) remoteStreamImg.hidden = true;
      video.removeAttribute('src');
      video.srcObject = stream;
      video.controls = false;
      await video.play();
      await listCameras();

      const videoTrack = stream.getVideoTracks()[0];
      syncActualFacingMode(videoTrack);
      resizeCanvases();

      const localPc = new RTCPeerConnection({ iceServers: ICE_SERVERS });
      whipPc = localPc;
      const sender = localPc.addTrack(videoTrack, stream);

      try {
        const params = sender.getParameters();
        if (!params.encodings) params.encodings = [{}];
        params.encodings[0].maxBitrate = 1400000;
        params.encodings[0].maxFramerate = 30;
        await sender.setParameters(params);
      } catch (_) {}

      const resourceUrl = await negotiateWhipWhep(
        `/webrtc/${encodeURIComponent(roomId)}/whip`,
        localPc
      );
      if (currentGen !== runGeneration) {
        if (resourceUrl) fetch(resourceUrl, { method: 'DELETE', keepalive: true }).catch(() => {});
        try { localPc.close(); } catch (_) {}
        return;
      }
      whipResourceUrl = resourceUrl;

      await new Promise(r => window.setTimeout(r, 350));
      if (currentGen !== runGeneration) return;

      await fetch('/api/streams/rtsp/', {
        method: 'DELETE',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({ stream_id: roomId })
      }).catch(() => {});

      const rtspRes = await fetch('/api/streams/rtsp/', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': getCookie('csrftoken')
        },
        body: JSON.stringify({
          stream_id: roomId,
          rtsp_url: `rtsp://127.0.0.1:8554/${roomId}`,
          label: cleanLabel,
          fps: targetAiFps,
          persist: false
        })
      });
      const rtspData = await rtspRes.json();
      if (currentGen !== runGeneration) return;
      if (!rtspRes.ok || !rtspData.ok) {
        throw new Error(rtspData.error || 'Không thể kích hoạt luồng AI nội bộ.');
      }
      activeRtspStreamId = roomId;

      mediaMode = 'camera';
      currentVideoFileName = '';
      consecutiveErrors = 0;
      running = true;

      applyCameraMirrorState();
      syncPhoneBroadcasterUI();
      await requestWakeLock();

      placeholder.classList.add('hidden');
      startButton.disabled = true;
      uploadButton.disabled = true;
      stopButton.disabled = false;

      const camSide = currentFacingMode === 'environment' ? 'Cam sau' : 'Cam trước';
      setServerState('ready', `WebRTC: ${roomId}`);
      addEvent(`Đang phát WebRTC 30 FPS (${camSide}) · Phòng: “${roomId}”.`, 'normal');
      showToast(`Đang phát phòng "${roomId}"`, 'success');

      startRenderLoop();
      sseSource = new EventSource(`/api/stream/events/?stream_id=${encodeURIComponent(roomId)}`);
      sseSource.onmessage = event => {
        if (!running || mediaMode !== 'camera' || currentGen !== runGeneration) return;
        try {
          const data = JSON.parse(event.data);
          if (!data || !data.status || data.status === 'IDLE') return;
          updatePoseRenderTargets(data);
          updateStatus(data);
        } catch (_) {}
      };
    } catch (error) {
      cleanupWebRtcConnections();
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
        stream = null;
      }
      startButton.disabled = false;
      syncPhoneBroadcasterUI();
      addEvent(`Lỗi phát WebRTC: ${error.message}`, 'fall');
      showToast(`Lỗi phát WebRTC: ${error.message}`, 'error');
    } finally {
      startButton.classList.remove('is-loading');
    }
  }

  async function switchPhoneWebRtcTrack(targetFacing = currentFacingMode, forcedDeviceId = '') {
    if (!whipPc) return;
    const prevFacing = currentFacingMode;

    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    video.srcObject = null;

    let newStream = null;
    try {
      newStream = await openCameraStream(targetFacing, forcedDeviceId);
    } catch (err) {
      addEvent(`Không đổi được camera: ${err.message}`, 'fall');
      try {
        newStream = await openCameraStream(prevFacing, '');
      } catch (_) {
        return;
      }
    }

    try {
      const newTrack = newStream.getVideoTracks()[0];
      const sender = whipPc.getSenders().find(s => s.track?.kind === 'video') || whipPc.getSenders()[0];
      if (sender && newTrack) {
        await sender.replaceTrack(newTrack);
      }

      stream = newStream;
      video.srcObject = newStream;
      await video.play();
      await listCameras();
      syncActualFacingMode(newTrack);
      resizeCanvases();
      applyCameraMirrorState();

      const camSide = currentFacingMode === 'user' ? 'Camera trước' : 'Camera sau';
      addEvent(`Đã chuyển sang ${camSide}.`, 'normal');
      showToast(`Đã chuyển sang ${camSide}`, 'info', 1600);
    } catch (error) {
      addEvent(`Lỗi đồng bộ luồng sau khi đổi camera: ${error.message}`, 'fall');
    }
  }

  async function startCamera(isCameraSwitch = false) {
    if (appMode === 'phone') {
      await startPhoneWebRTC();
      return;
    }

    unlockAudio();
    if (!navigator.mediaDevices?.getUserMedia) {
      addEvent('Trình duyệt không hỗ trợ getUserMedia (lưu ý: yêu cầu HTTPS).', 'fall');
      return;
    }

    startButton.disabled = true;
    startButton.classList.add('is-loading');
    uploadButton.disabled = true;

    try {
      stopCurrentMedia(false, isCameraSwitch);
      if (!isCameraSwitch) {
        await resetSession(true);
      }
      const currentGen = runGeneration;

      const localStream = await openCameraStream(
        currentFacingMode,
        useDeviceIdOverride ? cameraSelect.value : ''
      );
      if (currentGen !== runGeneration) {
        localStream.getTracks().forEach(t => t.stop());
        return;
      }
      stream = localStream;

      video.hidden = false;
      if (remoteStreamImg) remoteStreamImg.hidden = true;
      video.removeAttribute('src');
      video.srcObject = stream;
      video.controls = false;
      await video.play();
      await listCameras();

      const videoTrack = stream.getVideoTracks()[0];
      syncActualFacingMode(videoTrack);
      resizeCanvases();

      mediaMode = 'camera';
      currentVideoFileName = '';
      lastSentVideoTime = -1;
      consecutiveErrors = 0;
      running = true;

      applyCameraMirrorState();
      syncPhoneBroadcasterUI();

      placeholder.classList.add('hidden');
      startButton.disabled = true;
      uploadButton.disabled = false;
      stopButton.disabled = false;

      setServerState('ready', 'Đang giám sát');
      if (!isCameraSwitch) {
        addEvent('Đã bật camera và bắt đầu giám sát thời gian thực.', 'normal');
      } else {
        const camSide = currentFacingMode === 'user' ? 'Camera trước' : 'Camera sau';
        addEvent(`Đã chuyển sang ${camSide}.`, 'normal');
      }

      startRenderLoop();
      scheduleNext(0);
    } catch (error) {
      startButton.disabled = false;
      uploadButton.disabled = false;
      syncPhoneBroadcasterUI();
      addEvent(`Không mở được camera: ${error.message}`, 'fall');
      updateStatus({ status: 'NO_PERSON', persons: [] });
    } finally {
      startButton.classList.remove('is-loading');
    }
  }

  function attachMjpegFallback(targetStreamId, expectedGen) {
    if (expectedGen !== runGeneration || !running || mediaMode !== 'remote') return;
    if (whepResourceUrl) {
      fetch(whepResourceUrl, { method: 'DELETE', keepalive: true }).catch(() => {});
      whepResourceUrl = '';
    }
    if (whepPc) {
      try { whepPc.close(); } catch (_) {}
      whepPc = null;
    }
    stopRenderLoop();
    clearPoseRenderState();

    video.pause();
    video.srcObject = null;
    video.hidden = true;

    if (remoteStreamImg) {
      remoteStreamImg.hidden = false;
      remoteStreamImg.onload = () => {
        if (remoteStreamImg.naturalWidth > 0) {
          poseCanvas.width = remoteStreamImg.naturalWidth;
          poseCanvas.height = remoteStreamImg.naturalHeight;
        }
      };
      remoteStreamImg.src = `/api/stream/mjpeg/?stream_id=${encodeURIComponent(targetStreamId)}&t=${Date.now()}`;
    }
  }

  // Xem từ xa qua WebRTC WHEP 30 FPS (chống race-condition + tự dự phòng MJPEG)
  async function startRemoteViewer(explicitStreamId = '') {
    unlockAudio();
    stopCurrentMedia(false);
    const currentGen = runGeneration;

    const targetStreamId = (
      explicitStreamId ||
      remoteStreamSelect?.value ||
      remoteStreamsCache[0]?.stream_id ||
      ''
    );

    if (!targetStreamId) {
      showToast('Hãy chọn một ô camera trực tuyến để xem', 'info');
      return;
    }

    activeViewingStreamId = targetStreamId;
    if (streamIdInput) streamIdInput.value = targetStreamId;
    if (videoStage) videoStage.hidden = false;

    mediaMode = 'remote';
    running = true;
    peakProbability = 0;
    latestFallCount = 0;
    previousStatus = 'IDLE';
    activeFallTrackIds.clear();

    renderCameraTileStrip(remoteStreamsCache);
    applyCameraMirrorState();
    syncPhoneBroadcasterUI();

    placeholder.classList.add('hidden');
    clearPoseRenderState();
    poseCanvas.width = 640;
    poseCanvas.height = 480;

    startButton.disabled = true;
    uploadButton.disabled = true;
    stopButton.disabled = false;
    setServerState('ready', `Đang kết nối: ${targetStreamId}`);
    setStatusVisual('IDLE', 'ĐANG KẾT NỐI', `Đang mở luồng WebRTC từ phòng "${targetStreamId}"...`);

    let usingWebRtc = false;
    const localPc = new RTCPeerConnection({ iceServers: ICE_SERVERS });
    whepPc = localPc;

    try {
      localPc.addTransceiver('video', { direction: 'recvonly' });

      localPc.ontrack = event => {
        if (!running || mediaMode !== 'remote' || currentGen !== runGeneration) return;
        video.hidden = false;
        if (remoteStreamImg) remoteStreamImg.hidden = true;
        video.srcObject = event.streams[0];
        video.controls = false;
        video.play().catch(() => {});
      };

      localPc.onconnectionstatechange = () => {
        if (currentGen !== runGeneration || !running || mediaMode !== 'remote') return;
        if (localPc.connectionState === 'failed') {
          usingWebRtc = false;
          attachMjpegFallback(targetStreamId, currentGen);
          addEvent(`WebRTC gián đoạn — chuyển sang luồng dự phòng phòng “${targetStreamId}”.`, 'normal', true);
        }
      };

      const resourceUrl = await negotiateWhipWhep(
        `/webrtc/${encodeURIComponent(targetStreamId)}/whep`,
        localPc
      );

      // Nếu người dùng đã chuyển sang ô camera khác trong lúc chờ WebRTC
      if (currentGen !== runGeneration || !running) {
        if (resourceUrl) fetch(resourceUrl, { method: 'DELETE', keepalive: true }).catch(() => {});
        try { localPc.close(); } catch (_) {}
        return;
      }

      whepResourceUrl = resourceUrl;
      usingWebRtc = true;
      startRenderLoop();
      addEvent(`Đã kết nối luồng WebRTC 30 FPS phòng “${targetStreamId}”.`, 'normal');
    } catch (_) {
      if (currentGen !== runGeneration || !running) {
        try { localPc.close(); } catch (__) {}
        return;
      }
      usingWebRtc = false;
      attachMjpegFallback(targetStreamId, currentGen);
      addEvent(`Đã kết nối màn hình giám sát phòng “${targetStreamId}”.`, 'normal');
    }

    if (currentGen !== runGeneration || !running) return;

    sseSource = new EventSource(`/api/stream/events/?stream_id=${encodeURIComponent(targetStreamId)}`);
    sseSource.onmessage = event => {
      if (!running || mediaMode !== 'remote' || currentGen !== runGeneration) return;
      try {
        const data = JSON.parse(event.data);
        if (!data || !data.status || data.status === 'IDLE') return;
        setServerState('ready', `${usingWebRtc ? 'WebRTC' : 'Xem'}: ${targetStreamId}`);
        if (usingWebRtc) {
          updatePoseRenderTargets(data);
        }
        updateStatus(data);
      } catch (_) {}
    };
    sseSource.onerror = () => {
      if (running && mediaMode === 'remote' && currentGen === runGeneration) {
        setServerState('error', 'Đang kết nối lại luồng...');
      }
    };
  }

  function chooseVideoFile() {
    unlockAudio();
    videoFileInput.value = '';
    videoFileInput.click();
  }

  async function loadVideoFile(file) {
    if (!file) return;
    const supportedExtension = /\.(mp4|webm|mov|m4v)$/i.test(file.name);
    if (!file.type.startsWith('video/') && !supportedExtension) {
      addEvent('Định dạng video không được hỗ trợ. Hãy chọn tệp MP4, WebM hoặc MOV.', 'fall');
      showToast('Chỉ hỗ trợ tệp MP4, WebM hoặc MOV', 'error');
      return;
    }

    startButton.disabled = true;
    uploadButton.disabled = true;
    try {
      stopCurrentMedia(false);
      await resetSession(true);

      if (videoStage) videoStage.hidden = false;
      video.hidden = false;
      if (remoteStreamImg) remoteStreamImg.hidden = true;
      videoObjectUrl = URL.createObjectURL(file);
      video.srcObject = null;
      video.src = videoObjectUrl;
      video.controls = true;
      video.muted = true;
      videoEndLogged = false;
      currentVideoFileName = file.name;
      lastSentVideoTime = -1;
      consecutiveErrors = 0;

      await waitForVideoMetadata();
      resizeCanvases();
      mediaMode = 'video';
      running = true;

      applyCameraMirrorState();
      syncPhoneBroadcasterUI();

      placeholder.classList.add('hidden');
      startButton.disabled = false;
      uploadButton.disabled = false;
      stopButton.disabled = false;
      setServerState('ready', 'Đang phân tích video');

      const duration = Number.isFinite(video.duration) ? formatDuration(video.duration) : 'không xác định';
      addEvent(`Đã tải video “${file.name}” · thời lượng ${duration}.`, 'normal');

      isInitialVideoPlay = true;
      startRenderLoop();

      try {
        await video.play();
      } catch (_) {
        addEvent('Video đã sẵn sàng. Nhấn nút Play trên trình phát để bắt đầu.', 'normal');
      }
    } catch (error) {
      startButton.disabled = false;
      uploadButton.disabled = false;
      stopButton.disabled = true;
      addEvent(`Không mở được video: ${error.message}`, 'fall');
      stopCurrentMedia(false);
    }
  }

  function waitForVideoMetadata() {
    if (video.readyState >= 1) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const onLoaded = () => { cleanup(); resolve(); };
      const onError = () => { cleanup(); reject(new Error('Trình duyệt không giải mã được video.')); };
      const cleanup = () => {
        video.removeEventListener('loadedmetadata', onLoaded);
        video.removeEventListener('error', onError);
      };
      video.addEventListener('loadedmetadata', onLoaded, { once: true });
      video.addEventListener('error', onError, { once: true });
      video.load();
    });
  }

  function stopCurrentMedia(announce = true, preserveLandscape = false) {
    const oldMode = mediaMode;
    running = false;
    isInitialVideoPlay = false;
    abortCurrentRequest();
    stopRenderLoop();
    releaseWakeLock();
    cleanupWebRtcConnections();

    if (!preserveLandscape) {
      exitLandscapeStage();
    }

    if (sseSource) {
      try { sseSource.close(); } catch (_) {}
      sseSource = null;
    }

    if (scheduleTimer !== null) {
      window.clearTimeout(scheduleTimer);
      scheduleTimer = null;
    }

    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    video.load();
    video.controls = false;
    video.hidden = false;

    if (remoteStreamImg) {
      remoteStreamImg.removeAttribute('src');
      remoteStreamImg.hidden = true;
    }

    if (videoObjectUrl) URL.revokeObjectURL(videoObjectUrl);
    videoObjectUrl = null;
    mediaMode = 'idle';
    currentVideoFileName = '';
    lastSentVideoTime = -1;
    activeFallTrackIds.clear();

    clearPoseRenderState();
    applyCameraMirrorState();
    syncPhoneBroadcasterUI();

    placeholder.classList.remove('hidden');
    startButton.disabled = false;
    uploadButton.disabled = (appMode !== 'local');
    stopButton.disabled = true;
    videoStage.classList.remove('fall', 'suspected');
    fallFlash.classList.remove('visible');
    setServerState('ready', 'Hệ thống sẵn sàng');
    setStatusVisual('IDLE', 'CHỜ DỮ LIỆU', 'Hệ thống đã dừng.');

    if (announce && oldMode !== 'idle') {
      const msg =
        oldMode === 'video'
          ? 'Đã dừng phát video.'
          : oldMode === 'remote'
          ? 'Đã ngắt kết nối màn hình giám sát từ xa.'
          : 'Đã dừng camera.';
      addEvent(msg, 'normal');
    }
  }

  function resizeCanvases() {
    const sourceW = video.videoWidth || 640;
    const sourceH = video.videoHeight || 480;
    const maxDim = Math.max(sourceW, sourceH);

    const inferScale = Math.min(1, serverImgsz / maxDim);
    captureCanvas.width = Math.max(64, Math.round(sourceW * inferScale));
    captureCanvas.height = Math.max(64, Math.round(sourceH * inferScale));

    const displayScale = DISPLAY_MAX_DIM / maxDim;
    poseCanvas.width = Math.max(64, Math.round(sourceW * displayScale));
    poseCanvas.height = Math.max(64, Math.round(sourceH * displayScale));
  }

  // ---------------------------------------------------------------------------
  // 4. VÒNG LẶP SUY LUẬN & BÁM KHUNG XƯƠNG TỨC THÌ (HỖ TRỢ ĐỦ 4 TRẠNG THÁI FSM)
  // ---------------------------------------------------------------------------
  function scheduleNext(delay = null) {
    if (!running || mediaMode === 'remote' || whipPc) return;
    const interval = delay === null ? Number(fpsSelect.value || DEFAULT_FPS_INTERVAL_MS) : delay;
    if (scheduleTimer !== null) window.clearTimeout(scheduleTimer);
    scheduleTimer = window.setTimeout(() => {
      scheduleTimer = null;
      sendFrame();
    }, interval);
  }

  function updatePoseRenderTargets(data) {
    const now = performance.now();
    const imgW = data.image_width || captureCanvas.width || serverImgsz;
    const imgH = data.image_height || captureCanvas.height || Math.round(serverImgsz * 0.75);
    const sx = poseCanvas.width / imgW;
    const sy = poseCanvas.height / imgH;

    if (Array.isArray(data.connections) && data.connections.length > 0) {
      activeConnections = data.connections;
    }

    const persons = data.persons || [];
    const seenIds = new Set();

    persons.forEach(person => {
      const tid = person.track_id;
      seenIds.add(tid);

      const rawKps = person.keypoints || [];
      const scaledKps = rawKps.map(pt => {
        const x = Array.isArray(pt) ? pt[0] : pt.x;
        const y = Array.isArray(pt) ? pt[1] : pt.y;
        const conf = Array.isArray(pt) ? (pt[2] ?? 1.0) : (pt.conf ?? 1.0);
        return [x * sx, y * sy, conf];
      });

      const scaledBox = (person.bbox && person.bbox.length === 4)
        ? [
            person.bbox[0] * sx,
            person.bbox[1] * sy,
            person.bbox[2] * sx,
            person.bbox[3] * sy
          ]
        : null;

      const targetObj = {
        track_id: tid,
        status: person.status,
        diagnosis_state: person.diagnosis_state || (person.is_fall ? 'CONFIRMED_FALL' : 'NORMAL'),
        is_fall: Boolean(person.is_fall),
        is_suspected: Boolean(person.is_suspected),
        verify_remaining_sec: Number(person.verify_remaining_sec || 0),
        fall_probability: Number(person.fall_probability || 0),
        torso_angle: person.torso_angle,
        ang_vel: person.ang_vel,
        bbox: scaledBox,
        keypoints: scaledKps
      };

      const existing = poseTracksRender.get(tid);
      if (existing) {
        poseTracksRender.set(tid, {
          display: existing.display,
          target: targetObj,
          updatedAt: now
        });
      } else {
        poseTracksRender.set(tid, {
          display: {
            ...targetObj,
            bbox: scaledBox ? [...scaledBox] : null,
            keypoints: scaledKps.map(k => [...k])
          },
          target: targetObj,
          updatedAt: now
        });
      }
    });

    for (const tid of poseTracksRender.keys()) {
      if (!seenIds.has(tid)) {
        poseTracksRender.delete(tid);
      }
    }

    lastPoseUpdateAt = now;
  }

  function startRenderLoop() {
    if (renderAnimId !== null) return;
    const renderTick = (now) => {
      const hasWebRtcOverlay = (mediaMode === 'remote' && Boolean(whepPc));
      if (!running || (mediaMode === 'remote' && !hasWebRtcOverlay)) {
        renderAnimId = null;
        return;
      }
      renderImmediatePose(now);
      renderAnimId = window.requestAnimationFrame(renderTick);
    };
    renderAnimId = window.requestAnimationFrame(renderTick);
  }

  function stopRenderLoop() {
    if (renderAnimId !== null) {
      window.cancelAnimationFrame(renderAnimId);
      renderAnimId = null;
    }
  }

  function renderImmediatePose(now) {
    poseCtx.clearRect(0, 0, poseCanvas.width, poseCanvas.height);

    if (poseTracksRender.size === 0) return;
    if (now - lastPoseUpdateAt > RENDER_STALE_MS) {
      poseTracksRender.clear();
      return;
    }

    const alpha = (mediaMode === 'video' && video.paused) ? 1.0 : 0.65;

    poseTracksRender.forEach(entry => {
      const { display, target } = entry;
      const isFall = target.is_fall;
      const isSuspected = !isFall && target.is_suspected;
      const isResting = !isFall && !isSuspected && target.diagnosis_state === 'LYING_CONTROLLED';

      const strokeColor = isFall
        ? '#ff5267'
        : isSuspected
        ? '#ff9f0a'
        : isResting
        ? '#38bdf8'
        : '#34d6d1';
      const jointColor = isFall
        ? '#ff9aa7'
        : isSuspected
        ? '#ffe4b5'
        : isResting
        ? '#e0f2fe'
        : '#e9ffff';
      const boxColor = isFall
        ? 'rgba(255, 82, 103, 0.92)'
        : isSuspected
        ? 'rgba(255, 159, 10, 0.92)'
        : isResting
        ? 'rgba(56, 189, 248, 0.90)'
        : 'rgba(52, 214, 209, 0.88)';

      if (target.bbox && target.bbox.length === 4) {
        if (!display.bbox || display.bbox.length !== 4) {
          display.bbox = [...target.bbox];
        } else {
          for (let i = 0; i < 4; i++) {
            display.bbox[i] += (target.bbox[i] - display.bbox[i]) * alpha;
          }
        }

        const [bx1, by1, bx2, by2] = display.bbox;
        poseCtx.lineWidth = isFall || isSuspected ? 2.6 : 2.2;
        poseCtx.strokeStyle = boxColor;
        poseCtx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);

        const probPct = (target.fall_probability * 100).toFixed(0);
        const angleTxt = Number.isFinite(target.torso_angle) ? ` · ${Math.round(target.torso_angle)}°` : '';
        const label = `ID ${target.track_id} | ${target.status} (${probPct}%${angleTxt})`;

        poseCtx.font = '700 12px "Plus Jakarta Sans", sans-serif';
        const textWidth = poseCtx.measureText(label).width;
        const tagW = textWidth + 12;
        const tagH = 22;
        const tagX = Math.max(0, Math.min(bx1, poseCanvas.width - tagW));
        const tagY = by1 >= tagH ? (by1 - tagH) : Math.min(poseCanvas.height - tagH, by1 + 2);

        poseCtx.fillStyle = boxColor;
        poseCtx.fillRect(tagX, tagY, tagW, tagH);

        poseCtx.fillStyle = isFall ? '#ffffff' : '#0b1220';
        poseCtx.fillText(label, tagX + 6, tagY + 15);
      }

      target.keypoints.forEach((tPt, idx) => {
        const dPt = display.keypoints[idx];
        if (!dPt || tPt[2] <= 0.20 || dPt[2] <= 0.20) {
          display.keypoints[idx] = [...tPt];
        } else {
          dPt[0] += (tPt[0] - dPt[0]) * alpha;
          dPt[1] += (tPt[1] - dPt[1]) * alpha;
          dPt[2] = tPt[2];
        }
      });

      const kps = display.keypoints;
      poseCtx.lineWidth = 2.6;
      poseCtx.lineCap = 'round';
      poseCtx.strokeStyle = strokeColor;

      activeConnections.forEach(([a, b]) => {
        const p1 = kps[a];
        const p2 = kps[b];
        if (p1 && p2 && p1[2] > 0.20 && p2[2] > 0.20) {
          poseCtx.beginPath();
          poseCtx.moveTo(p1[0], p1[1]);
          poseCtx.lineTo(p2[0], p2[1]);
          poseCtx.stroke();
        }
      });

      kps.forEach(pt => {
        if (pt[2] > 0.20) {
          poseCtx.beginPath();
          poseCtx.fillStyle = jointColor;
          poseCtx.arc(pt[0], pt[1], 3.6, 0, Math.PI * 2);
          poseCtx.fill();
        }
      });
    });
  }

  async function sendFrame() {
    if (!running || mediaMode === 'remote' || whipPc) return;

    if (document.hidden || (mediaMode === 'video' && (video.paused || video.ended))) {
      scheduleNext(100);
      return;
    }

    if (requestInFlight || video.readyState < 2 || video.videoWidth === 0) {
      scheduleNext(16);
      return;
    }

    const isVideo = mediaMode === 'video';
    const currentVideoTs = isVideo ? video.currentTime : (performance.now() / 1000.0);
    if (isVideo && lastSentVideoTime >= 0 && Math.abs(currentVideoTs - lastSentVideoTime) < 0.002) {
      scheduleNext(16);
      return;
    }

    const currentGen = runGeneration;
    requestInFlight = true;
    const started = performance.now();
    const controller = new AbortController();
    activeAbortController = controller;
    const timeoutId = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      const blob = await new Promise(resolve => captureCanvas.toBlob(resolve, 'image/jpeg', 0.68));
      if (!blob) throw new Error('Không tạo được JPEG từ nguồn hình ảnh.');
      if (currentGen !== runGeneration || !running) return;

      const form = new FormData();
      form.append('image', blob, isVideo ? 'video-frame.jpg' : 'camera.jpg');
      form.append('session_id', sessionId);
      form.append('frame_ts', currentVideoTs.toFixed(4));

      const response = await fetch('/predict/', {
        method: 'POST',
        headers: { 'X-CSRFToken': getCookie('csrftoken') },
        body: form,
        signal: controller.signal
      });

      const data = await response.json();
      if (currentGen !== runGeneration || !running) return;
      if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);

      if (consecutiveErrors > 0) {
        consecutiveErrors = 0;
        setServerState('ready', isVideo ? 'Đang phân tích video' : 'Đang giám sát');
      }

      if (data.dropped) return;

      if (isVideo) lastSentVideoTime = currentVideoTs;
      updatePoseRenderTargets(data);
      updateStatus(data);
    } catch (error) {
      if (error.name === 'AbortError' || currentGen !== runGeneration) return;
      consecutiveErrors += 1;
      if (consecutiveErrors >= 3) {
        setServerState('error', 'Lỗi kết nối suy luận');
      }
      addEvent(`Lỗi xử lý khung hình: ${error.message}`, 'fall', true);
    } finally {
      window.clearTimeout(timeoutId);
      if (activeAbortController === controller) {
        activeAbortController = null;
      }
      requestInFlight = false;
      if (running && currentGen === runGeneration) {
        const elapsed = performance.now() - started;
        const backoff = consecutiveErrors >= 3 ? 500 : 0;
        const targetInterval = Number(fpsSelect.value || DEFAULT_FPS_INTERVAL_MS);
        scheduleNext(Math.max(8, targetInterval - elapsed) + backoff);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 5. CẬP NHẬT TRẠNG THÁI 4 GIAI ĐOẠN & GHI NHẬN SỰ CỐ ĐA ĐỐI TƯỢNG
  // ---------------------------------------------------------------------------
  function setStatusVisual(kind, title, description) {
    statusCard.classList.remove('status-idle', 'status-normal', 'status-fall', 'status-suspected', 'status-resting');
    const className =
      kind === 'FALL'
        ? 'status-fall'
        : kind === 'SUSPECTED'
        ? 'status-suspected'
        : kind === 'RESTING'
        ? 'status-resting'
        : kind === 'NORMAL'
        ? 'status-normal'
        : 'status-idle';
    statusCard.classList.add(className);
    statusText.textContent = title;
    statusDescription.textContent = description;
    syncCompactTelemetry(kind, title);
  }

  function updateStatus(data) {
    const probability = Number(data.fall_probability || 0);
    const threshold = Number(data.threshold || 45.77);
    peakProbability = Math.max(peakProbability, probability);
    latestFallCount = Number(data.fall_count || 0);

    probabilityText.textContent = `${probability.toFixed(1)}%`;
    probabilityFill.style.width = `${Math.min(100, probability)}%`;
    probabilityFill.style.background =
      data.is_fall || probability >= threshold
        ? '#ff5267'
        : data.is_suspected || probability >= threshold * 0.6
        ? '#ff9f0a'
        : '#41df8d';
    thresholdMark.style.left = `${threshold}%`;
    thresholdText.textContent = `${threshold.toFixed(2)}%`;
    fallCount.textContent = latestFallCount;
    fpsValue.textContent = Number(data.server_fps || 0).toFixed(1);
    if (data.device) deviceText.textContent = formatDeviceLabel(data.device);

    const persons = data.persons || [];
    const currentFallIds = new Set(persons.filter(p => p.is_fall).map(p => p.track_id));
    const newlyFallenIds = [...currentFallIds].filter(id => !activeFallTrackIds.has(id));

    const isFall = Boolean(data.is_fall);
    const isSuspected = !isFall && Boolean(data.is_suspected);
    const hasPerson = (data.person_count > 0);
    const allResting = hasPerson && persons.length > 0 && persons.every(p => p.diagnosis_state === 'LYING_CONTROLLED');

    if (isFall) {
      const idSummary = currentFallIds.size > 0
        ? `Cảnh báo: Xác nhận té ngã (ID: ${[...currentFallIds].join(', ')})!`
        : 'Cảnh báo: Xác nhận sự cố té ngã!';
      setStatusVisual('FALL', 'PHÁT HIỆN TÉ NGÃ', idSummary);
      syncCompactTelemetry('FALL', 'TÉ NGÃ', probability);
      videoStage.classList.remove('suspected');
      videoStage.classList.add('fall');
      fallFlash.classList.add('visible');

      const shouldTriggerAlert = newlyFallenIds.length > 0 || (previousStatus !== 'FALL' && currentFallIds.size === 0);
      if (shouldTriggerAlert) {
        const isVideo = mediaMode === 'video';
        const isRemoteStream = (mediaMode === 'remote' || appMode === 'phone');

        let snapshotDataUrl = '';
        if (mediaMode === 'remote' && !whepPc && data.alert_snapshot_b64) {
          snapshotDataUrl = data.alert_snapshot_b64;
        } else {
          renderImmediatePose(performance.now());
          snapshotDataUrl = captureCompositeSnapshot();
        }

        const primaryFallPerson = persons.find(p => p.is_fall) || persons[0] || null;
        const videoTime = isVideo ? formatDuration(video.currentTime) : '';
        const cameraLabel =
          data.stream_label ||
          (mediaMode === 'remote'
            ? (remoteStreamsCache.find(s => s.stream_id === activeViewingStreamId)?.label || activeViewingStreamId)
            : cameraSelect.options[cameraSelect.selectedIndex]?.text) ||
          'Camera mặc định';
        const sourceName = isVideo ? currentVideoFileName : cameraLabel;
        const clockTime = new Date().toLocaleTimeString('vi-VN', { hour12: false });
        const fullTimestamp = new Date().toLocaleString('vi-VN', { hour12: false });

        const wantEmail = Boolean(emailToggle?.checked);
        const wantZalo = Boolean(zaloToggle?.checked);
        const channelsList = [];
        if (wantZalo) channelsList.push('Zalo Bot');
        if (wantEmail) channelsList.push('Gmail');

        const record = {
          snapshot: snapshotDataUrl,
          probability,
          torsoAngle: primaryFallPerson ? Number(primaryFallPerson.torso_angle) : NaN,
          angVel: primaryFallPerson ? Number(primaryFallPerson.ang_vel) : NaN,
          clockTime,
          fullTimestamp,
          sourceType: isVideo ? 'video' : 'camera',
          videoName: sourceName,
          videoTime,
          trackIds: newlyFallenIds,
          emailEnabled: !isRemoteStream && wantEmail,
          zaloEnabled: !isRemoteStream && wantZalo,
          serverHandledAlert: isRemoteStream && (
            (wantEmail && serverEmailConfigured) || (wantZalo && serverZaloConfigured)
          ),
          channelsSummary: channelsList.join(' + ') || 'Tắt thông báo'
        };

        fallHistoryRecords.unshift(record);
        if (fallHistoryRecords.length > 100) fallHistoryRecords.pop();

        const { emailBadgeEl, zaloBadgeEl } = addFallHistoryCard(record);
        beepAlarm();

        if (!isRemoteStream && (wantEmail || wantZalo)) {
          triggerNotificationAlert({
            timestamp: fullTimestamp,
            probability,
            sourceType: isVideo ? 'video' : 'camera',
            videoName: sourceName,
            videoTime,
            snapshotDataUrl,
            sendEmail: wantEmail,
            sendZalo: wantZalo,
            isTest: false,
            emailBadgeEl,
            zaloBadgeEl
          });
        }
      }

      activeFallTrackIds = currentFallIds;
      previousStatus = 'FALL';
    } else if (isSuspected) {
      const secLeft = Number(data.verify_remaining_sec || 0).toFixed(1);
      setStatusVisual(
        'SUSPECTED',
        'ĐANG XÁC MINH TƯ THẾ',
        `Phát hiện sụt giảm đột ngột — xác nhận cảnh báo sau ${secLeft}s...`
      );
      syncCompactTelemetry('SUSPECTED', `XÁC MINH ${secLeft}s`, probability);
      videoStage.classList.remove('fall');
      videoStage.classList.add('suspected');
      fallFlash.classList.remove('visible');
      previousStatus = 'SUSPECTED';
    } else if (allResting) {
      setStatusVisual(
        'RESTING',
        'ĐANG NGHỈ NGƠI',
        `Phát hiện ${data.person_count} đối tượng đang nằm nghỉ an toàn (không có va chạm).`
      );
      syncCompactTelemetry('RESTING', 'NGHỈ NGƠI', probability);
      videoStage.classList.remove('fall', 'suspected');
      fallFlash.classList.remove('visible');
      if (previousStatus === 'FALL') addEvent('Trạng thái đã chuyển sang nghỉ ngơi an toàn.', 'normal');
      activeFallTrackIds.clear();
      previousStatus = 'RESTING';
    } else if (hasPerson) {
      setStatusVisual('NORMAL', 'BÌNH THƯỜNG', `Đang giám sát ${data.person_count} đối tượng an toàn.`);
      syncCompactTelemetry('NORMAL', 'AN TOÀN', probability);
      videoStage.classList.remove('fall', 'suspected');
      fallFlash.classList.remove('visible');
      if (previousStatus === 'FALL') {
        addEvent('Trạng thái đã trở lại bình thường.', 'normal');
      } else if (previousStatus === 'SUSPECTED') {
        addEvent('Đối tượng đã tự đứng dậy — đã hủy cảnh báo nghi ngờ.', 'normal', true);
      }
      activeFallTrackIds.clear();
      previousStatus = 'NORMAL';
    } else {
      setStatusVisual('IDLE', 'KHÔNG THẤY NGƯỜI', 'Hãy bảo đảm đối tượng nằm trong khung hình quan sát.');
      syncCompactTelemetry('IDLE', 'CHỜ NGƯỜI', probability);
      videoStage.classList.remove('fall', 'suspected');
      fallFlash.classList.remove('visible');
      activeFallTrackIds.clear();
      previousStatus = 'NO_PERSON';
    }
  }

  function addFallHistoryCard(record) {
    const empty = eventList.querySelector('.empty-log');
    if (empty) empty.remove();

    const card = document.createElement('div');
    card.className = 'fall-history-card';

    const sourceBadgeHtml = record.sourceType === 'video'
      ? `<span class="meta-chip video-chip" title="${escapeHtml(record.videoName)}">Video: ${escapeHtml(record.videoName)} · ${escapeHtml(record.videoTime)}</span>`
      : `<span class="meta-chip">${escapeHtml(record.videoName)}</span>`;

    const idBadgeHtml = record.trackIds && record.trackIds.length > 0
      ? `<span class="meta-chip">ID ${escapeHtml(record.trackIds.join(', '))}</span>`
      : '';

    let channelChipsHtml = '';
    if (record.serverHandledAlert) {
      channelChipsHtml = `<span class="meta-chip mail-sent-chip">Server tự động báo (${escapeHtml(record.channelsSummary)})</span>`;
    } else {
      if (record.zaloEnabled) {
        channelChipsHtml += `<span class="meta-chip zalo-sent-chip">Đang gửi Zalo...</span>`;
      }
      if (record.emailEnabled) {
        channelChipsHtml += `<span class="meta-chip mail-sent-chip">Đang gửi Gmail...</span>`;
      }
    }

    card.innerHTML = `
      <div class="fall-thumb-wrap" title="Bấm để phóng to ảnh">
        <img src="${record.snapshot}" alt="Khoảnh khắc té ngã lúc ${record.clockTime}">
        <span class="fall-thumb-zoom">Xem</span>
      </div>
      <div class="fall-card-info">
        <div class="fall-card-top">
          <span class="fall-card-title">Té ngã (${record.probability.toFixed(1)}%)</span>
          <span class="fall-card-clock">${record.clockTime}</span>
        </div>
        <div class="fall-card-tags">
          ${idBadgeHtml}
          ${sourceBadgeHtml}
          ${channelChipsHtml}
        </div>
      </div>
    `;

    card.querySelector('.fall-thumb-wrap').addEventListener('click', () => openSnapshotModal(record));

    eventList.prepend(card);
    while (eventList.children.length > 30) eventList.lastElementChild.remove();

    return {
      emailBadgeEl: card.querySelector('.mail-sent-chip'),
      zaloBadgeEl: card.querySelector('.zalo-sent-chip')
    };
  }

  async function resetSession(silent = false) {
    abortCurrentRequest();
    clearPoseRenderState();
    try {
      const form = new FormData();
      form.append('session_id', sessionId);

      const activeStreamId =
        appMode === 'remote'
          ? (activeViewingStreamId || remoteStreamSelect?.value || '')
          : appMode === 'phone'
          ? getActiveRoomId()
          : '';
      if (activeStreamId) {
        form.append('stream_id', activeStreamId);
      }

      await fetch('/reset/', {
        method: 'POST',
        headers: { 'X-CSRFToken': getCookie('csrftoken') },
        body: form
      });
      fallCount.textContent = '0';
      fpsValue.textContent = '—';
      probabilityText.textContent = '0.0%';
      probabilityFill.style.width = '0%';
      videoStage.classList.remove('fall', 'suspected');
      fallFlash.classList.remove('visible');
      syncCompactTelemetry('IDLE', 'CHỜ DỮ LIỆU', 0);
      previousStatus = 'IDLE';
      activeFallTrackIds.clear();
      lastSentVideoTime = -1;
      peakProbability = 0;
      latestFallCount = 0;
      videoEndLogged = false;
      if (!silent) {
        addEvent('Đã đặt lại phiên phân tích và bộ đếm.', 'normal');
        showToast('Đã đặt lại phiên phân tích');
      }
    } catch (error) {
      if (!silent) addEvent(error.message, 'fall');
    }
  }

  function handleVideoEnded() {
    if (mediaMode !== 'video' || videoEndLogged) return;
    running = false;
    abortCurrentRequest();
    if (scheduleTimer !== null) {
      window.clearTimeout(scheduleTimer);
      scheduleTimer = null;
    }
    videoEndLogged = true;
    stopButton.disabled = false;
    videoStage.classList.remove('fall', 'suspected');
    fallFlash.classList.remove('visible');
    setStatusVisual('IDLE', 'VIDEO HOÀN TẤT', `Đã phát hiện ${latestFallCount} sự kiện té ngã.`);
    addEvent(
      `Hoàn tất video “${currentVideoFileName}” · ${latestFallCount} sự kiện Fall · cao nhất ${peakProbability.toFixed(1)}%.`,
      latestFallCount > 0 ? 'fall' : 'normal'
    );
  }

  async function handleVideoPlay() {
    if (mediaMode !== 'video') return;
    unlockAudio();

    if (isInitialVideoPlay) {
      isInitialVideoPlay = false;
    } else if (video.ended || video.currentTime < 0.2) {
      await resetSession(true);
    }

    videoEndLogged = false;
    running = true;
    stopButton.disabled = false;
    startRenderLoop();
    scheduleNext(0);
  }

  async function handleVideoSeeked() {
    if (mediaMode !== 'video' || isInitialVideoPlay) return;
    const jumped =
      lastSentVideoTime >= 0 &&
      (video.currentTime < lastSentVideoTime || Math.abs(video.currentTime - lastSentVideoTime) > 0.35);

    if (jumped) {
      await resetSession(true);
      if (!video.paused && !video.ended) {
        running = true;
        startRenderLoop();
        scheduleNext(0);
      }
    }
  }

  function formatDuration(seconds) {
    const safeSeconds = Math.max(0, Math.floor(Number(seconds) || 0));
    const minutes = Math.floor(safeSeconds / 60);
    const remainder = safeSeconds % 60;
    return `${String(minutes).padStart(2, '0')}:${String(remainder).padStart(2, '0')}`;
  }

  function addEvent(message, type = 'normal', dedupe = false) {
    if (dedupe && eventList.firstElementChild?.dataset?.message === message) return;
    const empty = eventList.querySelector('.empty-log');
    if (empty) empty.remove();
    const row = document.createElement('div');
    row.className = `event-item ${type}`;
    row.dataset.message = message;
    const now = new Date().toLocaleTimeString('vi-VN', { hour12: false });
    row.innerHTML = `<i></i><div>${escapeHtml(message)}</div><span>${now}</span>`;
    eventList.prepend(row);
    while (eventList.children.length > 30) eventList.lastElementChild.remove();
  }

  function escapeHtml(value) {
    const div = document.createElement('div');
    div.textContent = String(value ?? '');
    return div.innerHTML;
  }

  function beepAlarm() {
    if (!soundToggle?.checked) return;

    const now = Date.now();
    if (now - lastBeepTime < BEEP_COOLDOWN_MS) return;
    lastBeepTime = now;

    try {
      audioContext ||= new (window.AudioContext || window.webkitAudioContext)();
      if (audioContext.state === 'suspended') audioContext.resume().catch(() => {});
      [0, 0.22, 0.44].forEach(offset => {
        const osc = audioContext.createOscillator();
        const gain = audioContext.createGain();
        osc.frequency.value = 880;
        gain.gain.setValueAtTime(0.001, audioContext.currentTime + offset);
        gain.gain.exponentialRampToValueAtTime(0.2, audioContext.currentTime + offset + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.001, audioContext.currentTime + offset + 0.16);
        osc.connect(gain).connect(audioContext.destination);
        osc.start(audioContext.currentTime + offset);
        osc.stop(audioContext.currentTime + offset + 0.18);
      });
    } catch (_) {}
  }

  // ---------------------------------------------------------------------------
  // 6. GẮN SỰ KIỆN UI & PHÍM TẮT HỖ TRỢ DEMO
  // ---------------------------------------------------------------------------
  modeTabs.forEach(tab => {
    tab.addEventListener('click', () => switchAppMode(tab.dataset.mode));
  });

  refreshStreamsBtn?.addEventListener('click', () => refreshAvailableStreams(true));

  remoteStreamSelect?.addEventListener('change', () => {
    if (mediaMode === 'remote' && running) {
      startRemoteViewer(remoteStreamSelect.value);
    }
  });

  startButton.addEventListener('click', () => {
    if (appMode === 'remote') {
      startRemoteViewer();
    } else {
      startCamera(false);
    }
  });

  uploadButton.addEventListener('click', chooseVideoFile);
  videoFileInput.addEventListener('change', event => loadVideoFile(event.target.files?.[0]));

  stopButton.addEventListener('click', () => {
    if (appMode === 'remote') {
      closeRemoteViewerToGallery();
    } else {
      stopCurrentMedia(true);
    }
  });

  resetButton.addEventListener('click', () => resetSession(false));
  soundToggle?.addEventListener('change', () => { if (soundToggle.checked) unlockAudio(); });

  clearLogButton.addEventListener('click', () => {
    fallHistoryRecords = [];
    eventList.innerHTML = `
      <div class="empty-log">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" opacity="0.6" aria-hidden="true">
          <circle cx="12" cy="12" r="10"/>
          <polyline points="12 6 12 12 14 14"/>
        </svg>
        <span>Chưa có sự cố nào được ghi nhận.</span>
      </div>`;
    showToast('Đã xóa lịch sử sự cố');
  });

  cameraSelect.addEventListener('change', async () => {
    if (mediaMode !== 'camera' || isSwitchingCamera) return;
    isSwitchingCamera = true;
    try {
      const selectedId = cameraSelect.value;
      useDeviceIdOverride = Boolean(selectedId);
      if (appMode === 'phone' && whipPc) {
        await switchPhoneWebRtcTrack(currentFacingMode, selectedId);
      } else {
        await startCamera(true);
      }
    } finally {
      isSwitchingCamera = false;
    }
  });

  video.addEventListener('loadedmetadata', () => {
    if (video.videoWidth) resizeCanvases();
  });
  video.addEventListener('resize', () => {
    if (video.videoWidth) resizeCanvases();
  });
  video.addEventListener('ended', handleVideoEnded);
  video.addEventListener('play', handleVideoPlay);
  video.addEventListener('seeked', handleVideoSeeked);

  window.addEventListener('keydown', event => {
    const tag = (event.target?.tagName || '').toLowerCase();
    const isTyping = tag === 'input' || tag === 'textarea' || tag === 'select';

    if (event.key === 'Escape') {
      if (addRtspModal && !addRtspModal.hidden) closeAddRtspModal();
      else if (snapshotModal && !snapshotModal.hidden) closeSnapshotModal();
      else if (isStageLandscape) exitLandscapeStage();
      return;
    }

    if (isTyping) return;

    // Phím B: bật/tắt nhanh chế độ thu gọn bảng bên khi thuyết trình trên máy chiếu
    if (event.key.toLowerCase() === 'b' && window.innerWidth > 1060) {
      applySidebarCollapsedState(!isSidebarCollapsed, true);
    }
  });

  const onFullscreenChange = () => {
    if (!getFullscreenElement() && usedNativeFullscreen) {
      exitLandscapeStage();
    }
  };
  document.addEventListener('fullscreenchange', onFullscreenChange);
  document.addEventListener('webkitfullscreenchange', onFullscreenChange);

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && running) {
      if (appMode === 'phone') requestWakeLock();
      if (mediaMode !== 'remote' || whepPc) {
        startRenderLoop();
        if (!whipPc) scheduleNext(0);
      }
    }
  });

  const handleOrientationResize = () => {
    setTimeout(() => {
      if (video.videoWidth) resizeCanvases();
      syncPhoneBroadcasterUI();
      updateModeSlider(true);
    }, 220);
  };
  window.addEventListener('resize', handleOrientationResize);
  window.addEventListener('orientationchange', handleOrientationResize);
  screen.orientation?.addEventListener?.('change', handleOrientationResize);
  window.addEventListener('beforeunload', () => {
    stopRemoteStreamPolling();
    stopCurrentMedia(false);
  });

  // Khởi tạo ban đầu
  initModeSliderObserver();
  initSettings();
})();
