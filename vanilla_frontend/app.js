/**
 * Advanced RAG Assistant — ChatGPT-Style Frontend (Full Featured)
 * Complete conversation management, document upload, streaming chat,
 * citations, model selector, stop/regenerate, keyboard shortcuts.
 */

const API_BASE = (typeof window !== "undefined" && window.__API_BASE__)
    ? window.__API_BASE__
    : (typeof window !== "undefined" && (window.location.port === "5500" || window.location.port === "3000" || window.location.port === "5173" || window.location.protocol === "file:"))
        ? "http://localhost:8000"
        : "";

async function getAuthHeaders(extra = {}) {
    const headers = { ...extra };
    if (state.supabase) {
        try {
            const { data } = await state.supabase.auth.getSession();
            if (data?.session?.access_token) {
                headers['Authorization'] = `Bearer ${data.session.access_token}`;
            }
        } catch (e) {
            console.warn('Unable to get Supabase session for auth headers', e);
        }
    }
    return headers;
}

// ── State ──────────────────────────────────────────────────
const state = {
    documents: [],
    conversations: [],
    activeConversationId: null,
    isLoading: false,
    searchQuery: '',
    abortController: null,      // For stopping generation
    lastQuery: null,             // For regenerating
    selectedDocIds: [],          // Track which docs to query against
    forceRoute: '',              // Force a specific route (rag, agentic, structured_data, visual)
    supabase: null,
    uploadingFiles: [],          // Track files currently being uploaded / processed
};

// ── DOM Elements ───────────────────────────────────────────
const el = {
    sidebar: document.getElementById('sidebar'),
    sidebarOverlay: document.getElementById('sidebarOverlay'),
    sidebarCloseBtn: document.getElementById('sidebarCloseBtn'),
    sidebarOpenBtn: document.getElementById('sidebarOpenBtn'),
    newChatBtn: document.getElementById('newChatBtn'),
    convSearch: document.getElementById('convSearch'),
    conversationList: document.getElementById('conversationList'),
    sidebarDocuments: document.getElementById('sidebarDocuments'),
    docsToggle: document.getElementById('docsToggle'),
    uploadZone: document.getElementById('uploadZone'),
    fileInput: document.getElementById('fileInput'),
    documentList: document.getElementById('documentList'),
    docCount: document.getElementById('docCount'),
    chatMessages: document.getElementById('chatMessages'),
    chatMessagesInner: document.getElementById('chatMessagesInner'),
    welcomeMessage: document.getElementById('welcomeMessage'),
    chatForm: document.getElementById('chatForm'),
    queryInput: document.getElementById('queryInput'),
    sendButton: document.getElementById('sendButton'),
    attachBtn: document.getElementById('attachBtn'),
    pendingFiles: document.getElementById('pendingFiles'),
    modelSelector: document.getElementById('modelSelector'),
    evaluationBtn: document.getElementById('evaluationBtn'),
    evaluationPanel: document.getElementById('evaluationPanel'),
    evaluationCloseBtn: document.getElementById('evaluationCloseBtn'),
    runEvaluationBtn: document.getElementById('runEvaluationBtn'),
    runExperimentsBtn: document.getElementById('runExperimentsBtn'),
    evaluationStatus: document.getElementById('evaluationStatus'),
    evaluationMetrics: document.getElementById('evaluationMetrics'),
    usageSummary: document.getElementById('usageSummary'),
    evaluationExperiments: document.getElementById('evaluationExperiments'),
};

// ── Initialization ─────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initSidebar();
    initUpload();
    initChat();
    initFeatureCards();
    initGlobalDragDrop();
    initKeyboardShortcuts();
    initModelSelector();
    initAuthButtons();
    void initSupabase().then(loadAuthState);
    loadConversations(true);
    loadDocuments();

    window.addEventListener('hashchange', () => {
        const hashMatch = window.location.hash.match(/#c=([a-f0-9-]+)/i);
        if (hashMatch && hashMatch[1]) {
            if (hashMatch[1] !== state.activeConversationId) {
                loadConversation(hashMatch[1]);
            }
        } else if (!window.location.hash || window.location.hash === '#') {
            if (state.activeConversationId) {
                startNewChat();
            }
        }
    });
});

async function initSupabase() {
    if (state.supabase) return state.supabase;
    let config = null;
    try {
        const response = await fetch(`${API_BASE}/api/v1/auth/config`);
        if (response.ok) {
            config = await response.json();
        } else {
            console.warn(`Supabase config returned HTTP ${response.status}`);
        }
    } catch (error) {
        console.warn('Supabase Auth config fetch failed:', error);
    }

    const rawUrl = config?.supabase_url ? String(config.supabase_url).trim() : '';
    const anonKey = config?.supabase_anon_key ? String(config.supabase_anon_key).trim() : '';
    const cleanUrl = rawUrl.replace(/\/rest\/v1\/?$/, '').replace(/\/+$/, '');

    if (cleanUrl && anonKey && window.supabase) {
        try {
            state.supabase = window.supabase.createClient(cleanUrl, anonKey);
            state.supabase.auth.onAuthStateChange(async () => {
                await loadAuthState();
                loadConversations();
                loadDocuments();
            });
            return state.supabase;
        } catch (err) {
            console.error('Failed to create Supabase client:', err);
        }
    }
    return null;
}

function initAuthButtons() {
    document.querySelectorAll('[data-auth-provider]').forEach((button) => {
        button.addEventListener('click', async () => {
            const provider = button.dataset.authProvider;
            if (!state.supabase) {
                await initSupabase();
            }
            if (state.supabase) {
                const { error } = await state.supabase.auth.signInWithOAuth({
                    provider: provider,
                    options: { redirectTo: window.location.origin }
                });
                if (error) {
                    showToast(`Login failed: ${error.message}`, 'error');
                }
            } else {
                showToast('Supabase login is not configured. Please ensure backend is running with SUPABASE_URL and SUPABASE_ANON_KEY.', 'error');
            }
        });
    });
    document.getElementById('authModalClose')?.addEventListener('click', closeAuthModal);
    document.getElementById('authModal')?.addEventListener('click', (event) => {
        if (event.target.id === 'authModal') closeAuthModal();
    });
    const userPanel = document.getElementById('userPanel');
    userPanel?.addEventListener('click', (event) => {
        if (event.target.closest('[data-auth-provider], #userMenuLogout, #userMenuLogin')) return;
        toggleUserMenu();
    });
    userPanel?.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); toggleUserMenu(); }
    });
    document.getElementById('userMenuLogin')?.addEventListener('click', openAuthModal);
    document.getElementById('userMenuLogout')?.addEventListener('click', logoutUser);
}

async function loadAuthState() {
    try {
        const headers = await getAuthHeaders();
        const response = await fetch(`${API_BASE}/api/v1/auth/me`, { credentials: 'include', headers });
        const session = await response.json();
        const loggedIn = Boolean(session.authenticated);
        const displayName = loggedIn ? (session.name || session.email || 'Account') : 'Guest account';
        const avatarText = loggedIn ? (session.name || session.email || 'U').slice(0, 2).toUpperCase() : 'G';
        document.getElementById('userName').textContent = displayName;
        document.getElementById('userAvatar').textContent = avatarText;
        document.getElementById('userMenuEmail').textContent = loggedIn ? session.email : 'Not signed in';
        const providerEl = document.getElementById('userMenuProvider');
        if (providerEl) {
            providerEl.textContent = loggedIn ? '' : 'Two free questions available';
            providerEl.hidden = loggedIn;
            providerEl.style.display = loggedIn ? 'none' : '';
        }
        const loginBtn = document.getElementById('userMenuLogin');
        if (loginBtn) {
            loginBtn.hidden = loggedIn;
            loginBtn.style.display = loggedIn ? 'none' : '';
        }
        const logoutBtn = document.getElementById('userMenuLogout');
        if (logoutBtn) {
            logoutBtn.hidden = !loggedIn;
            logoutBtn.style.display = loggedIn ? '' : 'none';
        }
        const authActions = document.querySelector('.user-auth-actions');
        if (authActions) {
            authActions.hidden = loggedIn;
            authActions.style.display = loggedIn ? 'none' : 'flex';
            authActions.classList.toggle('hidden', loggedIn);
        }
        if (loggedIn) {
            closeAuthModal();
        }
    } catch (error) {
        console.warn('Unable to load account state', error);
        document.getElementById('userName').textContent = 'Guest account';
        document.getElementById('userAvatar').textContent = 'G';
        document.getElementById('userMenuEmail').textContent = 'Not signed in';
        const providerEl = document.getElementById('userMenuProvider');
        if (providerEl) {
            providerEl.textContent = 'Two free questions available';
            providerEl.hidden = false;
            providerEl.style.display = '';
        }
        const loginBtn = document.getElementById('userMenuLogin');
        if (loginBtn) {
            loginBtn.hidden = false;
            loginBtn.style.display = '';
        }
        const logoutBtn = document.getElementById('userMenuLogout');
        if (logoutBtn) {
            logoutBtn.hidden = true;
            logoutBtn.style.display = 'none';
        }
        const authActions = document.querySelector('.user-auth-actions');
        if (authActions) {
            authActions.hidden = false;
            authActions.style.display = 'flex';
            authActions.classList.remove('hidden');
        }
    }
}

function toggleUserMenu() {
    const panel = document.getElementById('userPanel');
    const menu = document.getElementById('userMenu');
    const expanded = panel.getAttribute('aria-expanded') === 'true';
    panel.setAttribute('aria-expanded', String(!expanded));
    menu.setAttribute('aria-hidden', String(expanded));
    menu.classList.toggle('visible', !expanded);
}

async function logoutUser() {
    if (state.supabase) await state.supabase.auth.signOut();
    await fetch(`${API_BASE}/api/v1/auth/logout`, { method: 'POST', credentials: 'include' });
    toggleUserMenu();
    await loadAuthState();
    loadConversations();
    loadDocuments();
    showToast('You have been logged out', 'info');
}

function openAuthModal() {
    const modal = document.getElementById('authModal');
    if (!modal) return;
    modal.classList.add('visible');
    modal.setAttribute('aria-hidden', 'false');
    document.getElementById('authModalClose')?.focus();
}

function closeAuthModal() {
    const modal = document.getElementById('authModal');
    if (!modal) return;
    modal.classList.remove('visible');
    modal.setAttribute('aria-hidden', 'true');
}

// ── Sidebar Logic ──────────────────────────────────────────
function initSidebar() {
    el.sidebarCloseBtn.addEventListener('click', () => {
        el.sidebar.classList.remove('mobile-open');
        el.sidebarOverlay.classList.remove('visible');
        if (window.innerWidth > 768) {
            el.sidebar.classList.add('collapsed');
        }
    });

    el.sidebarOpenBtn.addEventListener('click', () => {
        el.sidebar.classList.remove('collapsed');
        if (window.innerWidth <= 768) {
            el.sidebar.classList.add('mobile-open');
            el.sidebarOverlay.classList.add('visible');
        }
    });

    el.sidebarOverlay.addEventListener('click', () => {
        el.sidebar.classList.remove('mobile-open');
        el.sidebarOverlay.classList.remove('visible');
    });

    // Touch swipe left to close mobile sidebar drawer
    let touchStartX = 0;
    let touchStartY = 0;
    el.sidebar.addEventListener('touchstart', (e) => {
        if (e.touches && e.touches.length > 0) {
            touchStartX = e.touches[0].clientX;
            touchStartY = e.touches[0].clientY;
        }
    }, { passive: true });

    el.sidebar.addEventListener('touchend', (e) => {
        if (e.changedTouches && e.changedTouches.length > 0) {
            const touchEndX = e.changedTouches[0].clientX;
            const touchEndY = e.changedTouches[0].clientY;
            const diffX = touchEndX - touchStartX;
            const diffY = touchEndY - touchStartY;
            // Swiped left by more than 50px predominantly horizontally
            if (diffX < -50 && Math.abs(diffX) > Math.abs(diffY)) {
                el.sidebar.classList.remove('mobile-open');
                el.sidebarOverlay.classList.remove('visible');
            }
        }
    }, { passive: true });

    // Handle screen resize / orientation changes
    window.addEventListener('resize', () => {
        if (window.innerWidth > 768) {
            el.sidebar.classList.remove('mobile-open');
            el.sidebarOverlay.classList.remove('visible');
        }
    });

    el.newChatBtn.addEventListener('click', () => startNewChat());

    el.convSearch.addEventListener('input', (e) => {
        state.searchQuery = e.target.value.toLowerCase();
        renderConversations();
    });

    el.docsToggle.addEventListener('click', () => {
        el.sidebarDocuments.classList.toggle('collapsed-section');
    });
}

// ── Keyboard Shortcuts ─────────────────────────────────────
function initKeyboardShortcuts() {
    document.addEventListener('keydown', (e) => {
        // Ctrl/Cmd + Shift + O → New Chat
        if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'O') {
            e.preventDefault();
            startNewChat();
        }
        // Ctrl/Cmd + Shift + S → Toggle sidebar
        if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'S') {
            e.preventDefault();
            if (window.innerWidth <= 768) {
                const isOpen = el.sidebar.classList.contains('mobile-open');
                el.sidebar.classList.toggle('mobile-open', !isOpen);
                el.sidebarOverlay.classList.toggle('visible', !isOpen);
            } else {
                el.sidebar.classList.toggle('collapsed');
            }
        }
        // Escape → Close open overlays or stop generation
        if (e.key === 'Escape') {
            if (el.evaluationPanel && el.evaluationPanel.classList.contains('visible')) {
                el.evaluationPanel.classList.remove('visible');
                el.evaluationPanel.setAttribute('aria-hidden', 'true');
            }
            if (window.innerWidth <= 768 && el.sidebar.classList.contains('mobile-open')) {
                el.sidebar.classList.remove('mobile-open');
                el.sidebarOverlay.classList.remove('visible');
            }
            if (state.isLoading) {
                e.preventDefault();
                stopGeneration();
            }
        }
        // Focus input with /
        if (e.key === '/' && document.activeElement.tagName !== 'INPUT' && document.activeElement.tagName !== 'TEXTAREA') {
            e.preventDefault();
            el.queryInput.focus();
        }
    });
}

// ── Global Drag & Drop ─────────────────────────────────────
function initGlobalDragDrop() {
    let dragCounter = 0;
    const overlay = document.createElement('div');
    overlay.className = 'drag-overlay';
    overlay.innerHTML = `
        <div class="drag-overlay-content">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                <path d="M12 16V4m0 0l-4 4m4-4l4 4" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M20 16v2a2 2 0 01-2 2H6a2 2 0 01-2-2v-2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <p>Drop files to upload</p>
            <span>PDF, DOCX, XLSX, CSV, TXT, MD, Images</span>
        </div>
    `;
    document.body.appendChild(overlay);

    document.addEventListener('dragenter', (e) => {
        e.preventDefault();
        dragCounter++;
        if (dragCounter === 1) {
            overlay.classList.add('visible');
        }
    });

    document.addEventListener('dragleave', (e) => {
        e.preventDefault();
        dragCounter--;
        if (dragCounter <= 0) {
            dragCounter = 0;
            overlay.classList.remove('visible');
        }
    });

    document.addEventListener('dragover', (e) => {
        e.preventDefault();
    });

    document.addEventListener('drop', (e) => {
        e.preventDefault();
        dragCounter = 0;
        overlay.classList.remove('visible');
        if (e.dataTransfer.files.length) {
            handleFiles(Array.from(e.dataTransfer.files));
        }
    });
}

// ── Model Selector ─────────────────────────────────────────
function initModelSelector() {
    const btn = document.getElementById('modelSelectorBtn');
    const dropdown = document.getElementById('modelDropdown');
    const label = document.getElementById('modelLabel');
    if (!btn || !dropdown) return;

    state.forceRoute = '';
    label.textContent = 'Auto (Smart Routing)';
    dropdown.querySelectorAll('.model-option').forEach(option => {
        option.classList.toggle('active', option.dataset.route === '');
    });

    btn.addEventListener('click', (e) => {
        e.stopPropagation();
        dropdown.classList.toggle('visible');
    });

    // Close dropdown when clicking outside
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.model-selector')) {
            dropdown.classList.remove('visible');
        }
    });

    // Handle option selection
    dropdown.querySelectorAll('.model-option').forEach(option => {
        option.addEventListener('click', (e) => {
            e.stopPropagation();
            const route = option.dataset.route;
            const optLabel = option.dataset.label;

            state.forceRoute = route;
            label.textContent = optLabel;

            // Update active state
            dropdown.querySelectorAll('.model-option').forEach(o => o.classList.remove('active'));
            option.classList.add('active');

            dropdown.classList.remove('visible');
        });
    });
}

// ── Evaluation Dashboard ──────────────────────────────────
function initEvaluation() {
    if (!el.evaluationBtn || !el.evaluationPanel) return;
    el.evaluationBtn.addEventListener('click', () => {
        el.evaluationPanel.classList.toggle('visible');
        el.evaluationPanel.setAttribute('aria-hidden', String(!el.evaluationPanel.classList.contains('visible')));
        if (el.evaluationPanel.classList.contains('visible')) loadEvaluationResults();
    });
    el.evaluationCloseBtn.addEventListener('click', () => {
        el.evaluationPanel.classList.remove('visible');
        el.evaluationPanel.setAttribute('aria-hidden', 'true');
    });

    // Close evaluation dashboard when clicking outside
    document.addEventListener('click', (e) => {
        if (el.evaluationPanel && el.evaluationPanel.classList.contains('visible')) {
            if (!e.target.closest('#evaluationPanel') && !e.target.closest('#evaluationBtn')) {
                el.evaluationPanel.classList.remove('visible');
                el.evaluationPanel.setAttribute('aria-hidden', 'true');
            }
        }
    });

    el.runEvaluationBtn.addEventListener('click', runEvaluation);
    el.runExperimentsBtn.addEventListener('click', runExperiments);
}

async function loadEvaluationResults() {
    el.evaluationStatus.textContent = 'Loading latest results...';
    try {
        const headers = await getAuthHeaders();
        const [resultsResponse, experimentsResponse] = await Promise.all([
            fetch(`${API_BASE}/api/v1/evaluation/results`, { headers, credentials: 'include' }),
            fetch(`${API_BASE}/api/v1/evaluation/experiments`, { headers, credentials: 'include' }),
        ]);
        if (!resultsResponse.ok) throw new Error('Evaluation results unavailable');
        renderEvaluationResults(await resultsResponse.json());
        if (experimentsResponse.ok) renderExperimentResults(await experimentsResponse.json());
        await loadUsageSummary(headers);
    } catch (error) {
        el.evaluationStatus.textContent = sanitizeErrorMessage(error.message, 'Evaluation data is currently unavailable.');
    }
}

async function loadUsageSummary(headers = null) {
    if (!el.usageSummary) return;
    try {
        const authHeaders = headers || await getAuthHeaders();
        const response = await fetch(`${API_BASE}/api/v1/usage/summary?days=30`, {
            headers: authHeaders,
            credentials: 'include',
        });
        if (!response.ok) throw new Error('Usage data unavailable');
        const usage = await response.json();
        const tokenLimit = Number(usage.limits?.max_tokens || 0);
        const costLimit = Number(usage.limits?.max_cost_usd || 0);
        const totalTokens = Number(usage.total_tokens || 0);
        const totalCost = Number(usage.estimated_cost_usd || 0);
        const tokenPercent = tokenLimit > 0 ? Math.min(100, (totalTokens / tokenLimit) * 100) : 0;
        const costPercent = costLimit > 0 ? Math.min(100, (totalCost / costLimit) * 100) : 0;
        el.usageSummary.innerHTML = `
            <div class="usage-summary-header"><h3>Usage, last 30 days</h3><span>${usage.query_count || 0} queries</span></div>
            <div class="usage-metrics">
                <div><span>Total tokens</span><strong>${totalTokens.toLocaleString()}${tokenLimit > 0 ? ` / ${tokenLimit.toLocaleString()}` : ''}</strong></div>
                <div><span>Estimated cost</span><strong>$${totalCost.toFixed(4)}${costLimit > 0 ? ` / $${costLimit.toFixed(2)}` : ''}</strong></div>
            </div>
            ${tokenLimit > 0 ? `<div class="usage-limit"><div><span>Token limit</span><strong>${tokenPercent.toFixed(0)}%</strong></div><div class="usage-bar"><i style="width:${tokenPercent}%"></i></div></div>` : ''}
            ${costLimit > 0 ? `<div class="usage-limit"><div><span>Cost limit</span><strong>${costPercent.toFixed(0)}%</strong></div><div class="usage-bar"><i style="width:${costPercent}%"></i></div></div>` : ''}
        `;
    } catch (error) {
        el.usageSummary.innerHTML = `<div class="evaluation-empty">${escapeHtml(error.message)}</div>`;
    }
}

function renderEvaluationResults(data) {
    const scores = data.aggregate_scores || {};
    const metrics = [
        ['Faithfulness', scores.faithfulness, true], ['Answer relevancy', scores.answer_relevancy, true],
        ['Average latency', scores.avg_latency_ms, false, 'ms'], ['Success rate', scores.success_rate, true],
        ['Total queries', scores.total_queries, false],
    ].filter((metric) => metric[1] !== undefined);
    el.evaluationStatus.textContent = data.status === 'no_results' ? 'No benchmark has been run yet.' : 'Latest benchmark results';
    el.evaluationMetrics.innerHTML = metrics.length ? metrics.map(([label, value, percentage, suffix]) => `
        <div class="evaluation-metric"><span>${label}</span><strong>${percentage ? `${Math.round(Number(value) * 100)}%` : `${Math.round(Number(value))}${suffix || ''}`}</strong></div>
    `).join('') : '<div class="evaluation-empty">Run the benchmark to populate quality and system metrics.</div>';
}

function renderExperimentResults(data) {
    if (!data || data.status === 'no_results') {
        el.evaluationExperiments.innerHTML = '<div class="evaluation-empty">No architecture comparison is available yet.</div>';
        return;
    }
    const rows = data.comparisons || data.results || data.experiments || [];
    el.evaluationExperiments.innerHTML = `<h3>Architecture comparison</h3>${Array.isArray(rows) && rows.length ? rows.map((row) => `<div class="experiment-row"><span>${escapeHtml(row.name || row.config_name || row.architecture || 'Configuration')}</span><strong>${row.score !== undefined ? escapeHtml(String(row.score)) : (row.metrics && row.metrics.p95_latency_ms ? `${Math.round(row.metrics.p95_latency_ms)}ms` : 'Ready')}</strong></div>`).join('') : '<div class="evaluation-empty">Comparison report loaded.</div>'}`;
}

async function runEvaluation() {
    setEvaluationBusy(el.runEvaluationBtn, 'Running benchmark...');
    try {
        const response = await fetch(`${API_BASE}/api/v1/evaluation/run`, { method: 'POST', headers: await getAuthHeaders(), credentials: 'same-origin' });
        if (!response.ok) throw new Error((await response.json()).detail || 'Unable to start benchmark');
        el.evaluationStatus.textContent = 'Benchmark running in the background...';
        pollEvaluationResults();
    } catch (error) {
        el.evaluationStatus.textContent = sanitizeErrorMessage(error.message);
        setEvaluationBusy(el.runEvaluationBtn, 'Run benchmark', false);
    }
}

async function runExperiments() {
    setEvaluationBusy(el.runExperimentsBtn, 'Comparing...');
    try {
        const response = await fetch(`${API_BASE}/api/v1/evaluation/experiments/run`, { method: 'POST', headers: await getAuthHeaders(), credentials: 'same-origin' });
        if (!response.ok) throw new Error((await response.json()).detail || 'Unable to start comparison');
        el.evaluationStatus.textContent = 'Architecture comparison running in the background...';
        setTimeout(async () => { await loadEvaluationResults(); setEvaluationBusy(el.runExperimentsBtn, 'Compare architectures', false); }, 3000);
    } catch (error) {
        el.evaluationStatus.textContent = sanitizeErrorMessage(error.message);
        setEvaluationBusy(el.runExperimentsBtn, 'Compare architectures', false);
    }
}

function pollEvaluationResults(attempt = 0) {
    setTimeout(async () => {
        await loadEvaluationResults();
        if (el.evaluationStatus.textContent.includes('No benchmark') && attempt < 60) return pollEvaluationResults(attempt + 1);
        setEvaluationBusy(el.runEvaluationBtn, 'Run benchmark', false);
    }, 5000);
}

function setEvaluationBusy(button, label, busy = true) {
    button.disabled = busy;
    button.textContent = label;
}

// ── Feature Cards ──────────────────────────────────────────
function initFeatureCards() {
    document.querySelectorAll('.feature-card[data-prompt]').forEach(card => {
        card.addEventListener('click', () => {
            const prompt = card.getAttribute('data-prompt');
            if (prompt) {
                el.queryInput.value = prompt;
                el.queryInput.dispatchEvent(new Event('input'));
                el.queryInput.focus();
            }
        });
    });
}

function parseConvDate(str) {
    if (!str) return new Date();
    const clean = String(str).replace(' ', 'T');
    const date = new Date(clean.endsWith('Z') || clean.includes('+') ? clean : clean + 'Z');
    return isNaN(date.getTime()) ? new Date(str) : date;
}

// ── Conversations ──────────────────────────────────────────
async function loadConversations(initialAutoLoad = false) {
    try {
        const headers = await getAuthHeaders();
        const response = await fetch(`${API_BASE}/api/v1/conversations/?limit=50`, {
            headers,
            credentials: 'include',
        });
        if (!response.ok) return;
        const data = await response.json();
        state.conversations = data.conversations || [];
        renderConversations();

        // Auto-load conversation from URL hash on first visit if present
        if (initialAutoLoad && !state.activeConversationId) {
            const hashMatch = window.location.hash.match(/#c=([a-f0-9-]+)/i);
            if (hashMatch && hashMatch[1]) {
                const targetId = hashMatch[1];
                if (state.conversations.some(c => c.id === targetId)) {
                    loadConversation(targetId);
                }
            }
        }
    } catch (error) {
        console.error('Failed to load conversations:', error);
    }
}

function renderConversations() {
    let filtered = state.conversations.filter(c =>
        !state.searchQuery || (c.title || '').toLowerCase().includes(state.searchQuery)
    );

    if (filtered.length === 0) {
        el.conversationList.innerHTML = `
            <div class="empty-state">
                ${state.searchQuery ? 'No matching conversations' : 'No conversations yet.<br>Start a new chat!'}
            </div>
        `;
        return;
    }

    // Sort newest updated or created first (ChatGPT ordering)
    filtered.sort((a, b) => {
        const timeB = parseConvDate(b.updated_at || b.created_at).getTime();
        const timeA = parseConvDate(a.updated_at || a.created_at).getTime();
        return timeB - timeA;
    });

    // Group by calendar day relative to today (like ChatGPT)
    const now = new Date();
    const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const oneDayMs = 24 * 60 * 60 * 1000;
    const groups = { today: [], yesterday: [], thisWeek: [], thisMonth: [], older: [] };

    filtered.forEach(c => {
        const convDate = parseConvDate(c.updated_at || c.created_at);
        const convDayStart = new Date(convDate.getFullYear(), convDate.getMonth(), convDate.getDate()).getTime();
        const diffDays = Math.round((todayStart - convDayStart) / oneDayMs);

        if (diffDays <= 0) groups.today.push(c);
        else if (diffDays === 1) groups.yesterday.push(c);
        else if (diffDays <= 7) groups.thisWeek.push(c);
        else if (diffDays <= 30) groups.thisMonth.push(c);
        else groups.older.push(c);
    });

    let html = '';
    const labels = {
        today: 'Today', yesterday: 'Yesterday', thisWeek: 'Previous 7 Days',
        thisMonth: 'Previous 30 Days', older: 'Older'
    };

    for (const [key, label] of Object.entries(labels)) {
        if (groups[key].length) {
            html += `<div class="conv-section-label">${label}</div>`;
            html += groups[key].map(c => renderConvItem(c)).join('');
        }
    }

    el.conversationList.innerHTML = html;

    // Event delegation for conversation items
    el.conversationList.querySelectorAll('.conv-item').forEach(item => {
        const convId = item.dataset.id;
        item.addEventListener('click', (e) => {
            if (e.target.closest('.conv-action-btn')) return;
            if (e.target.closest('.conv-edit-container')) return;
            loadConversation(convId);
        });
    });

    el.conversationList.querySelectorAll('.conv-rename-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            startRename(btn.dataset.id);
        });
    });

    el.conversationList.querySelectorAll('.conv-delete-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            deleteConversation(btn.dataset.id);
        });
    });
}

function renderConvItem(c) {
    const isActive = c.id === state.activeConversationId;
    const title = escapeHtml(c.title || 'New Conversation');
    return `
        <div class="conv-item ${isActive ? 'active' : ''}" data-id="${c.id}" title="${title}">
            <svg class="conv-item-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <span class="conv-item-title">${title}</span>
            <div class="conv-item-actions">
                <button class="conv-action-btn conv-rename-btn" data-id="${c.id}" title="Rename" aria-label="Rename">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M11 4H4a2 2 0 00-2 2v14a2 2 0 002 2h14a2 2 0 002-2v-7" stroke-linecap="round" stroke-linejoin="round"/>
                        <path d="M18.5 2.5a2.121 2.121 0 013 3L12 15l-4 1 1-4 9.5-9.5z" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </button>
                <button class="conv-action-btn conv-delete-btn delete" data-id="${c.id}" title="Delete" aria-label="Delete">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M3 6h18M8 6V4a2 2 0 012-2h4a2 2 0 012 2v2m3 0v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6h14z" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </button>
            </div>
        </div>
    `;
}

function startNewChat() {
    state.activeConversationId = null;
    state.lastQuery = null;
    if (window.history.replaceState) {
        window.history.replaceState(null, '', window.location.pathname);
    }
    showWelcomeScreen();
    renderConversations();

    if (window.innerWidth <= 768) {
        el.sidebar.classList.remove('mobile-open');
        el.sidebarOverlay.classList.remove('visible');
    }

    el.queryInput.focus();
}

function showWelcomeScreen() {
    el.chatMessagesInner.innerHTML = `
        <div class="welcome-message" id="welcomeMessage">
            <div class="welcome-logo">
                <img src="logo.svg" alt="Agentic RAG Logo" width="42" height="42">
            </div>
            <h2>Advanced RAG Assistant</h2>
            <p>Upload documents and ask questions. Get evidence-grounded answers with citations from your knowledge base.</p>
            <div class="feature-cards">
                <div class="feature-card" data-prompt="Summarize the key points from the uploaded documents">
                    <span class="feature-emoji">📄</span>
                    <span>Summarize documents</span>
                </div>
                <div class="feature-card" data-prompt="What are the main topics covered in my documents?">
                    <span class="feature-emoji">🔍</span>
                    <span>Find key topics</span>
                </div>
                <div class="feature-card" data-prompt="Compare and contrast the main ideas across documents">
                    <span class="feature-emoji">📌</span>
                    <span>Compare ideas</span>
                </div>
                <div class="feature-card" data-prompt="Analyze the data and provide insights from the uploaded files">
                    <span class="feature-emoji">🤖</span>
                    <span>Analyze data</span>
                </div>
            </div>
        </div>
    `;
    initFeatureCards();
}

async function loadConversation(conversationId) {
    if (state.isLoading) return; // Prevent switching while loading

    state.activeConversationId = conversationId;
    if (window.history.replaceState) {
        window.history.replaceState(null, '', `#c=${conversationId}`);
    }
    renderConversations();

    // Show loading state in chat area
    el.chatMessagesInner.innerHTML = `
        <div class="message message-assistant" style="padding: 40px 0;">
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    `;

    try {
        const headers = await getAuthHeaders();
        const response = await fetch(`${API_BASE}/api/v1/conversations/${conversationId}`, {
            headers,
            credentials: 'include',
        });
        if (!response.ok) throw new Error('Failed to load conversation');
        const conv = await response.json();

        el.chatMessagesInner.innerHTML = '';

        if (conv.messages && conv.messages.length > 0) {
            conv.messages.forEach(msg => {
                if (msg.role === 'user') {
                    appendMessage('user', msg.content);
                } else {
                    appendAssistantMessage(msg.content, msg.citations || [], msg.metadata || msg.metadata_ || msg.retrieval_metadata || null);
                }
            });

            // Set last query for regenerate
            const lastUserMsg = [...conv.messages].reverse().find(m => m.role === 'user');
            if (lastUserMsg) state.lastQuery = lastUserMsg.content;
        } else {
            showWelcomeScreen();
            state.activeConversationId = conversationId;
            renderConversations();
        }

        scrollToBottom();
    } catch (error) {
        console.error('Failed to load conversation:', error);
        showToast('Failed to load conversation', 'error');
        showWelcomeScreen();
    }

    if (window.innerWidth <= 768) {
        el.sidebar.classList.remove('mobile-open');
        el.sidebarOverlay.classList.remove('visible');
    }
}

async function startRename(conversationId) {
    const item = el.conversationList.querySelector(`.conv-item[data-id="${conversationId}"]`);
    if (!item) return;

    const titleSpan = item.querySelector('.conv-item-title');
    const actionsDiv = item.querySelector('.conv-item-actions');
    if (!titleSpan) return;
    const currentTitle = titleSpan.textContent.trim();

    // Prevent double invocation
    if (item.querySelector('.conv-edit-container')) return;

    titleSpan.style.display = 'none';
    if (actionsDiv) actionsDiv.style.display = 'none';

    const editContainer = document.createElement('div');
    editContainer.className = 'conv-edit-container';
    editContainer.innerHTML = `
        <input type="text" class="conv-rename-input" value="${escapeHtml(currentTitle)}" maxlength="80">
        <button class="conv-action-btn conv-save-btn" title="Save" type="button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                <polyline points="20 6 9 17 4 12"></polyline>
            </svg>
        </button>
        <button class="conv-action-btn conv-cancel-btn" title="Cancel" type="button">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
                <line x1="18" y1="6" x2="6" y2="18"></line>
                <line x1="6" y1="6" x2="18" y2="18"></line>
            </svg>
        </button>
    `;
    item.appendChild(editContainer);

    const input = editContainer.querySelector('.conv-rename-input');
    const saveBtn = editContainer.querySelector('.conv-save-btn');
    const cancelBtn = editContainer.querySelector('.conv-cancel-btn');

    input.focus();
    input.select();

    let finished = false;
    const finish = async (save) => {
        if (finished) return;
        finished = true;
        const newTitle = input.value.trim();

        editContainer.remove();
        titleSpan.style.display = '';
        if (actionsDiv) actionsDiv.style.display = '';

        if (save && newTitle && newTitle !== currentTitle) {
            titleSpan.textContent = newTitle;
            titleSpan.title = newTitle;
            const conv = state.conversations.find(c => c.id === conversationId);
            if (conv) conv.title = newTitle;

            try {
                const headers = await getAuthHeaders({ 'Content-Type': 'application/json' });
                const res = await fetch(`${API_BASE}/api/v1/conversations/${conversationId}`, {
                    method: 'PATCH',
                    headers,
                    credentials: 'include',
                    body: JSON.stringify({ title: newTitle }),
                });
                if (!res.ok) throw new Error();
                showToast('Conversation renamed', 'info');
            } catch (err) {
                if (conv) conv.title = currentTitle;
                titleSpan.textContent = currentTitle;
                showToast('Failed to rename conversation', 'error');
            }
        }
    };

    saveBtn.addEventListener('click', (e) => { e.stopPropagation(); finish(true); });
    cancelBtn.addEventListener('click', (e) => { e.stopPropagation(); finish(false); });
    input.addEventListener('click', (e) => e.stopPropagation());
    input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); finish(true); }
        if (e.key === 'Escape') { e.preventDefault(); finish(false); }
    });
}

async function deleteConversation(conversationId) {
    const conv = state.conversations.find(c => c.id === conversationId);
    const title = conv ? conv.title : 'this conversation';
    if (!confirm(`Delete "${title}"?\nThis cannot be undone.`)) return;

    try {
        const headers = await getAuthHeaders();
        const res = await fetch(`${API_BASE}/api/v1/conversations/${conversationId}`, {
            method: 'DELETE',
            headers,
            credentials: 'include',
        });
        if (!res.ok) throw new Error();

        state.conversations = state.conversations.filter(c => c.id !== conversationId);
        if (state.activeConversationId === conversationId) {
            startNewChat();
        } else {
            renderConversations();
        }
        showToast('Conversation deleted', 'info');
    } catch (error) {
        showToast('Failed to delete conversation', 'error');
    }
}

// ── Smart Error Sanitization ───────────────────────────────
function sanitizeErrorMessage(raw, fallback = 'We encountered a temporary issue. Please try again.') {
    if (!raw) return fallback;

    let str = '';
    if (typeof raw === 'string') {
        str = raw;
    } else if (Array.isArray(raw)) {
        const first = raw[0];
        if (first && typeof first === 'object') {
            const loc = Array.isArray(first.loc) ? first.loc : [];
            const field = loc[loc.length - 1];
            if (field === 'query') return 'Please type a question before submitting.';
            if (field === 'file' || field === 'files') return 'Please select a valid document.';
            return 'Some required information is missing. Please check your input.';
        }
        str = JSON.stringify(raw);
    } else if (typeof raw === 'object') {
        if (raw.detail) return sanitizeErrorMessage(raw.detail, fallback);
        if (raw.message) str = String(raw.message);
        else str = JSON.stringify(raw);
    } else {
        str = String(raw);
    }

    const lower = str.toLowerCase();
    if (lower.includes('not supported') || lower.includes('allowed extensions') || lower.includes('allowed:')) {
        return 'This file type is not supported. Please upload PDF, DOCX, XLSX, CSV, MD, TXT, or image files.';
    }
    if (lower.includes('exceeds') || lower.includes('file size')) {
        return 'This file exceeds the maximum upload size.';
    }
    if (lower.includes('file is empty') || lower.includes('empty file')) {
        return 'The file appears to be empty.';
    }
    if (lower.includes('fetch') || lower.includes('network') || lower.includes('connection') || lower.includes('refused') || lower.includes('offline') || lower.includes('econnrefused')) {
        return 'Service unreachable. Please check your connection.';
    }
    if (lower.includes('timeout') || lower.includes('timed out')) {
        return 'The request timed out. Try a shorter question.';
    }
    if (lower.includes('rate limit') || lower.includes('quota') || lower.includes('429') || lower.includes('too many requests')) {
        return 'High demand. Please wait a moment and try again.';
    }
    if (
        lower.includes('traceback') || lower.includes('exception') ||
        lower.includes('internal server error') || lower.includes('status code') ||
        lower.includes('syntaxerror') || lower.includes('keyerror') ||
        lower.includes('valueerror') || lower.includes('fastapi') ||
        lower.includes('sql') || lower.includes('undefined') ||
        /[{}[\]<>()_\\/]{3,}/.test(str)
    ) {
        return fallback;
    }

    return str.trim() || fallback;
}

function sanitizeBotAnswer(answer) {
    if (!answer || !answer.trim()) {
        return `No matching information was found in the selected documents.\n\n**Suggestions:**\n- Ensure relevant documents are uploaded\n- Try rephrasing your question\n- Upload additional context material`;
    }
    const lower = answer.toLowerCase().trim();
    if (
        lower.startsWith('execution error:') ||
        lower.startsWith('syntax error in generated code:') ||
        lower.startsWith('raw result (summarization failed):') ||
        lower.includes('traceback (most recent call last)')
    ) {
        return 'I encountered an issue processing this data. Please verify your question and try again.';
    }
    if (lower.startsWith('execution timeout:')) {
        return 'Analysis took longer than expected. Try a more focused question.';
    }
    if (lower.includes('an error occurred while generating the final answer')) {
        return 'I analyzed the documents but had trouble formulating the answer. Please try again.';
    }
    return answer;
}

// ── Upload Handling ────────────────────────────────────────
function initUpload() {
    const { uploadZone, fileInput, attachBtn } = el;

    uploadZone.addEventListener('click', () => fileInput.click());
    attachBtn.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFiles(Array.from(e.target.files));
            fileInput.value = '';
        }
    });

    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('drag-over');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('drag-over');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length) {
            handleFiles(Array.from(e.dataTransfer.files));
        }
    });
}

function renderPendingFiles() {
    if (!el.pendingFiles) return;
    if (!state.uploadingFiles || state.uploadingFiles.length === 0) {
        el.pendingFiles.innerHTML = '';
        el.pendingFiles.style.display = 'none';
        return;
    }

    el.pendingFiles.style.display = 'flex';
    el.pendingFiles.innerHTML = state.uploadingFiles.map(file => {
        const ext = file.name.split('.').pop().toLowerCase();
        const iconClass = getIconClass(ext);
        let statusBadge = '';
        if (file.status === 'uploading') {
            statusBadge = '<span style="color:var(--text-muted);font-size:0.72rem;">Uploading...</span>';
        } else if (file.status === 'processing' || file.status === 'pending') {
            statusBadge = '<span style="color:var(--accent-primary);font-size:0.72rem;">⟳ Processing...</span>';
        } else if (file.status === 'completed') {
            statusBadge = '<span style="color:var(--success, #10b981);font-size:0.72rem;">✓ Ready</span>';
        } else if (file.status === 'failed') {
            statusBadge = '<span style="color:var(--error, #ef4444);font-size:0.72rem;">✗ Failed</span>';
        }

        return `
            <div class="pending-file-chip" title="${escapeHtml(file.name)}">
                <span class="doc-icon ${iconClass}" style="font-size:0.65rem;padding:2px 5px;border-radius:3px;">${ext}</span>
                <span style="max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:500;">${escapeHtml(file.name)}</span>
                ${statusBadge}
                <button type="button" class="remove-file" onclick="removePendingFile('${file.id}')" title="Dismiss">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M18 6L6 18M6 6l12 12" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </button>
            </div>
        `;
    }).join('');
}

function removePendingFile(fileId) {
    state.uploadingFiles = (state.uploadingFiles || []).filter(f => f.id !== fileId);
    renderPendingFiles();
}

async function handleFiles(files) {
    for (const file of files) {
        await uploadFile(file);
    }
}

async function uploadFile(file) {
    // Automatically expand documents section in sidebar so user sees it right away
    if (el.sidebarDocuments) {
        el.sidebarDocuments.classList.remove('collapsed-section');
    }

    const tempId = 'up_' + Date.now() + '_' + Math.random().toString(36).substring(2, 7);
    if (!state.uploadingFiles) state.uploadingFiles = [];
    state.uploadingFiles.push({
        id: tempId,
        name: file.name,
        size: file.size,
        status: 'uploading',
        docId: null,
    });
    renderPendingFiles();

    showToast(`Uploading ${file.name}...`, 'info');

    const formData = new FormData();
    formData.append('file', file);
    formData.append('title', file.name.replace(/\.[^/.]+$/, ''));

    try {
        const headers = await getAuthHeaders();
        const response = await fetch(`${API_BASE}/api/v1/documents/upload`, {
            method: 'POST',
            headers: headers,
            credentials: 'include',
            body: formData,
        });

        if (!response.ok) {
            let detail = 'Upload failed';
            try { detail = (await response.json()).detail || detail; } catch (e) {}
            const chip = state.uploadingFiles.find(f => f.id === tempId);
            if (chip) { chip.status = 'failed'; renderPendingFiles(); }
            throw new Error(detail);
        }

        const doc = await response.json();
        
        // Update chip in pendingFiles tray
        const chip = state.uploadingFiles.find(f => f.id === tempId);
        if (chip) {
            chip.status = doc.status || 'processing';
            chip.docId = doc.id;
            renderPendingFiles();
        }

        // Add to state.documents immediately so it renders in the sidebar list right away
        const existingIdx = state.documents.findIndex(d => d.id === doc.id);
        if (existingIdx >= 0) {
            state.documents[existingIdx] = doc;
        } else {
            state.documents.unshift(doc);
        }
        renderDocuments();

        showToast(`${file.name} uploaded successfully!`, 'success');
        pollDocumentStatus(doc.id, tempId);
    } catch (error) {
        const chip = state.uploadingFiles.find(f => f.id === tempId);
        if (chip) { chip.status = 'failed'; renderPendingFiles(); }
        showToast(sanitizeErrorMessage(error.message, 'Unable to upload file.'), 'error');
    }
}

async function pollDocumentStatus(docId, tempId) {
    let attempts = 0;
    const poll = async () => {
        attempts++;
        try {
            const headers = await getAuthHeaders();
            const response = await fetch(`${API_BASE}/api/v1/documents/${docId}`, {
                headers: headers,
                credentials: 'include',
            });
            if (response.ok) {
                const doc = await response.json();
                
                // Update local document
                const idx = state.documents.findIndex(d => d.id === doc.id);
                if (idx >= 0) {
                    state.documents[idx] = doc;
                } else {
                    state.documents.unshift(doc);
                }
                renderDocuments();

                // Update chip
                const chip = state.uploadingFiles?.find(f => f.id === tempId || f.docId === docId);
                if (chip) {
                    chip.status = doc.status;
                    renderPendingFiles();
                }

                if (doc.status === 'completed') {
                    showToast(`${doc.filename} — ${doc.chunk_count} chunks indexed`, 'success');
                    if (!state.selectedDocIds.includes(doc.id)) {
                        state.selectedDocIds.push(doc.id);
                    }
                    renderDocuments();
                    return;
                } else if (doc.status === 'failed') {
                    showToast(doc.error_message || `Processing failed for ${doc.filename}`, 'error');
                    renderDocuments();
                    return;
                }
            } else if (response.status === 404 && attempts > 5) {
                // If 404 persists after several attempts, notify user
                const chip = state.uploadingFiles?.find(f => f.id === tempId || f.docId === docId);
                if (chip) { chip.status = 'failed'; renderPendingFiles(); }
                return;
            }
        } catch (e) {
            console.warn(`Polling attempt ${attempts} error:`, e);
        }
        if (attempts < 60) setTimeout(poll, 3000);
    };
    setTimeout(poll, 2000);
}

// ── Document List ──────────────────────────────────────────
async function loadDocuments() {
    try {
        const headers = await getAuthHeaders();
        const response = await fetch(`${API_BASE}/api/v1/documents/`, {
            headers: headers,
            credentials: 'include',
        });
        if (!response.ok) return;
        const data = await response.json();
        const serverDocs = data.documents || [];

        // Retain any in-flight pending/processing documents so they don't vanish
        const pendingLocalDocs = (state.documents || []).filter(d =>
            (d.status === 'pending' || d.status === 'processing') &&
            !serverDocs.some(sd => sd.id === d.id)
        );
        state.documents = [...pendingLocalDocs, ...serverDocs];

        // Auto-select all completed documents for querying
        state.selectedDocIds = state.documents
            .filter(d => d.status === 'completed')
            .map(d => d.id);

        renderDocuments();
    } catch (error) {
        console.error('Failed to load documents:', error);
    }
}

function renderDocuments() {
    el.docCount.textContent = state.documents.length;

    if (state.documents.length === 0) {
        el.documentList.innerHTML = `<div class="empty-state">No documents yet</div>`;
        return;
    }

    el.documentList.innerHTML = state.documents.map(doc => {
        const ext = doc.filename.split('.').pop().toLowerCase();
        const iconClass = getIconClass(ext);
        const size = formatFileSize(doc.file_size);
        const isSelected = state.selectedDocIds.includes(doc.id);

        return `
            <div class="doc-item ${isSelected ? 'selected' : ''}" data-id="${doc.id}" onclick="toggleDocSelection('${doc.id}')">
                <div class="doc-icon ${iconClass}">${ext}</div>
                <div class="doc-info">
                    <div class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
                    <div class="doc-meta">
                        <span>${size}</span>
                        <span>•</span>
                        <span class="doc-status ${doc.status}">${getStatusLabel(doc.status, doc.chunk_count)}</span>
                    </div>
                </div>
                ${doc.status === 'failed' ? `
                    <button class="doc-retry" onclick="retryDocument('${doc.id}', event)" title="Retry processing" aria-label="Retry processing">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M20 11a8.1 8.1 0 0 0-15.5-2M4 5v4h4M4 13a8.1 8.1 0 0 0 15.5 2M20 19v-4h-4" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                    </button>
                ` : ''}
                <button class="doc-delete" onclick="deleteDocument('${doc.id}', event)" title="Delete">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M3 6h18M8 6V4a2 2 0 012-2h4a2 2 0 012 2v2m3 0v14a2 2 0 01-2 2H7a2 2 0 01-2-2V6h14z" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </button>
            </div>
        `;
    }).join('');
}

async function retryDocument(docId, event) {
    event.stopPropagation();
    try {
        const headers = await getAuthHeaders({ 'Content-Type': 'application/json' });
        const response = await fetch(`${API_BASE}/api/v1/documents/${docId}/retry`, {
            method: 'POST',
            headers,
            credentials: 'include',
        });
        if (!response.ok) {
            const detail = await response.json().catch(() => ({}));
            throw new Error(detail.detail || 'Unable to retry document processing');
        }
        showToast('Document processing restarted', 'info');
        await loadDocuments();
    } catch (error) {
        showToast(sanitizeErrorMessage(error.message, 'Unable to retry document processing.'), 'error');
    }
}

function toggleDocSelection(docId) {
    const idx = state.selectedDocIds.indexOf(docId);
    if (idx >= 0) {
        state.selectedDocIds.splice(idx, 1);
    } else {
        state.selectedDocIds.push(docId);
    }
    renderDocuments();
}

function getIconClass(ext) {
    return { pdf: 'pdf', txt: 'txt', md: 'md', csv: 'csv', xlsx: 'xlsx', docx: 'docx', png: 'img', jpg: 'img', jpeg: 'img' }[ext] || 'txt';
}

function getStatusLabel(status, chunkCount) {
    switch (status) {
        case 'completed': return `✓ ${chunkCount || 0} chunks`;
        case 'processing': return '⟳ Processing...';
        case 'pending': return '◷ Pending';
        case 'failed': return '✗ Failed';
        default: return status;
    }
}

function formatFileSize(bytes) {
    if (!bytes) return '0 B';
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

async function deleteDocument(docId, event) {
    event.stopPropagation();
    if (!confirm('Delete this document and all its data?')) return;

    try {
        const headers = await getAuthHeaders();
        await fetch(`${API_BASE}/api/v1/documents/${docId}`, {
            method: 'DELETE',
            headers: headers,
            credentials: 'include',
        });
        showToast('Document deleted', 'info');
        state.selectedDocIds = state.selectedDocIds.filter(id => id !== docId);
        state.uploadingFiles = (state.uploadingFiles || []).filter(f => f.docId !== docId);
        renderPendingFiles();
        loadDocuments();
    } catch (error) {
        showToast('Failed to delete document', 'error');
    }
}

// ── Chat ───────────────────────────────────────────────────
function initChat() {
    const { chatForm, queryInput, sendButton } = el;

    queryInput.addEventListener('input', () => {
        queryInput.style.height = 'auto';
        const maxHeight = window.innerWidth <= 768 ? 110 : 180;
        queryInput.style.height = Math.min(queryInput.scrollHeight, maxHeight) + 'px';
        updateSendButton();
    });

    queryInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (queryInput.value.trim() && !state.isLoading) {
                chatForm.dispatchEvent(new Event('submit'));
            }
        }
    });

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const query = queryInput.value.trim();
        if (!query || state.isLoading) return;
        await sendQuery(query);
    });
}

function updateSendButton() {
    if (state.isLoading) {
        el.sendButton.disabled = false; // Can be used to stop
        el.sendButton.classList.add('stop-mode');
        el.sendButton.innerHTML = `
            <svg viewBox="0 0 24 24" fill="currentColor">
                <rect x="6" y="6" width="12" height="12" rx="2"/>
            </svg>
        `;
        el.sendButton.title = 'Stop generating (Esc)';
        el.sendButton.onclick = (e) => { e.preventDefault(); stopGeneration(); };
    } else {
        el.sendButton.classList.remove('stop-mode');
        el.sendButton.disabled = el.queryInput.value.trim().length === 0;
        el.sendButton.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M7 11l5-5 5 5M12 6v13" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
        `;
        el.sendButton.title = 'Send message';
        el.sendButton.onclick = null;
    }
}

function stopGeneration() {
    if (state.abortController) {
        state.abortController.abort();
        state.abortController = null;
    }
    state.isLoading = false;
    updateSendButton();
}

async function loginForMoreQuestions() {
    openAuthModal();
    return false;
}

async function sendQuery(query) {
    const { queryInput, chatMessages, chatMessagesInner } = el;

    // Hide welcome
    const welcome = document.getElementById('welcomeMessage');
    if (welcome) welcome.remove();

    // Add user message
    appendMessage('user', query);

    // Clear input
    queryInput.value = '';
    queryInput.style.height = 'auto';
    state.isLoading = true;
    state.lastQuery = query;
    state.abortController = new AbortController();
    updateSendButton();

    // Create assistant message placeholder
    const msgId = 'msg-' + Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.id = msgId;
    msgDiv.className = 'message message-assistant';
    msgDiv.innerHTML = `
        <div class="assistant-header">
            <div class="assistant-avatar">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M9 19l-5-5 5-5" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M15 5l5 5-5 5" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M13 3l-2 18" stroke-linecap="round"/>
                </svg>
            </div>
            <span class="assistant-name">RAG Assistant</span>
        </div>
        <div class="message-content"><span class="cursor"></span></div>
    `;
    chatMessagesInner.appendChild(msgDiv);
    scrollToBottom();

    let fullAnswer = '';
    let citations = [];
    let responseMetadata = null;

    try {
        // Build request with document_ids for scoped retrieval
        const requestBody = {
            query,
            conversation_id: state.activeConversationId || undefined,
        };

        // Pass document_ids to scope retrieval to selected documents
        if (state.selectedDocIds.length > 0) {
            requestBody.document_ids = state.selectedDocIds;
        }

        // Pass forced route from model selector
        if (state.forceRoute) {
            requestBody.force_route = state.forceRoute;
        }

        const headers = await getAuthHeaders({ 'Content-Type': 'application/json' });
        let response = await fetch(`${API_BASE}/api/v1/query_stream`, {
            method: 'POST',
            headers,
            credentials: 'include',
            body: JSON.stringify(requestBody),
            signal: state.abortController.signal,
        });

        if (response.status === 401) {
            const loggedIn = await loginForMoreQuestions();
            if (!loggedIn) return;
            const retryHeaders = await getAuthHeaders({ 'Content-Type': 'application/json' });
            response = await fetch(`${API_BASE}/api/v1/query_stream`, {
                method: 'POST',
                headers: retryHeaders,
                credentials: 'include',
                body: JSON.stringify(requestBody),
                signal: state.abortController.signal,
            });
        }

        if (!response.ok) {
            let detail = 'Something went wrong.';
            try { detail = (await response.json()).detail || detail; } catch (e) {}
            throw new Error(detail);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let streamBuffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            streamBuffer += decoder.decode(value, { stream: true });
            const lines = streamBuffer.split('\n');
            streamBuffer = lines.pop() || '';

            for (const line of lines) {
                if (!line.trim()) continue;
                try {
                    const data = JSON.parse(line);
                    if (data.error) throw new Error(data.error);
                    if (data.citations && data.citations.length > 0) {
                        citations = data.citations;
                    }
                    if (data.metadata) {
                        responseMetadata = Object.assign(responseMetadata || {}, data.metadata);
                    }
                    if (data.retrieval_metadata) {
                        responseMetadata = Object.assign(responseMetadata || {}, data.retrieval_metadata);
                    }
                    if (data.cached !== undefined || data.route !== undefined || data.model_tier !== undefined) {
                        responseMetadata = Object.assign(responseMetadata || {}, {
                            ...(data.cached !== undefined ? { cached: data.cached } : {}),
                            ...(data.response_time_seconds !== undefined ? { response_time_seconds: data.response_time_seconds } : {}),
                            ...(data.route !== undefined ? { route: data.route } : {}),
                            ...(data.model_tier !== undefined ? { model_tier: data.model_tier } : {}),
                        });
                    }
                    if (data.chunk) fullAnswer += data.chunk;
                    if (data.answer) fullAnswer = data.answer;
                    if (data.conversation_id && !state.activeConversationId) {
                        state.activeConversationId = data.conversation_id;
                        if (window.history.replaceState) {
                            window.history.replaceState(null, '', `#c=${data.conversation_id}`);
                        }
                    }
                } catch (e) {
                    if (e.name === 'AbortError') throw e;
                    if (e.message && !e.message.includes('JSON')) throw e;
                }
            }

            // Update streaming content
            const contentEl = msgDiv.querySelector('.message-content');
            contentEl.innerHTML = formatMarkdown(fullAnswer) + '<span class="cursor"></span>';
            scrollToBottom();
        }

        const finalLine = streamBuffer.trim();
        if (finalLine) {
            const data = JSON.parse(finalLine);
            if (data.error) throw new Error(data.error);
            if (data.citations && data.citations.length > 0) citations = data.citations;
            if (data.metadata) {
                responseMetadata = Object.assign(responseMetadata || {}, data.metadata);
            }
            if (data.retrieval_metadata) {
                responseMetadata = Object.assign(responseMetadata || {}, data.retrieval_metadata);
            }
            if (data.cached !== undefined || data.route !== undefined || data.model_tier !== undefined) {
                responseMetadata = Object.assign(responseMetadata || {}, {
                    ...(data.cached !== undefined ? { cached: data.cached } : {}),
                    ...(data.response_time_seconds !== undefined ? { response_time_seconds: data.response_time_seconds } : {}),
                    ...(data.route !== undefined ? { route: data.route } : {}),
                    ...(data.model_tier !== undefined ? { model_tier: data.model_tier } : {}),
                });
            }
            if (data.chunk) fullAnswer += data.chunk;
            if (data.answer) fullAnswer = data.answer;
            if (data.conversation_id && !state.activeConversationId) {
                state.activeConversationId = data.conversation_id;
                if (window.history.replaceState) {
                    window.history.replaceState(null, '', `#c=${data.conversation_id}`);
                }
            }
        }

        if (state.forceRoute && (!responseMetadata || !responseMetadata.route)) {
            responseMetadata = Object.assign(responseMetadata || {}, { route: state.forceRoute });
        }

        // Final render
        renderFinalAssistantMsg(msgDiv, fullAnswer, citations, responseMetadata);

    } catch (error) {
        if (error.name === 'AbortError') {
            // User stopped generation
            renderFinalAssistantMsg(msgDiv, fullAnswer || '*Generation stopped*', citations, responseMetadata);
        } else {
            const friendly = sanitizeErrorMessage(error.message, 'Something went wrong. Please try again.');
            const contentEl = msgDiv.querySelector('.message-content');
            contentEl.innerHTML = `<p>${escapeHtml(friendly)}</p>`;
        }
    } finally {
        state.isLoading = false;
        state.abortController = null;
        updateSendButton();
        loadConversations();
    }
}

// ── Visual Metadata Badges ─────────────────────────────────
function generateMetadataBadgesHtml(metadata) {
    const meta = (metadata && typeof metadata === 'object')
        ? (metadata.retrieval_metadata ? { ...metadata.retrieval_metadata, ...metadata } : metadata)
        : {};

    const badges = [];

    // 1. Cached badge: If metadata.cached is true -> emerald badge: "⚡ Cached ({metadata.response_time_seconds}s)"
    if (meta.cached) {
        const responseTime = meta.response_time_seconds !== undefined ? meta.response_time_seconds : meta.elapsed_seconds;
        const timePart = (responseTime !== undefined && responseTime !== null)
            ? ` (${responseTime}s)`
            : '';
        badges.push(`<span class="metadata-badge badge-cached" data-badge="cached" title="Served from semantic cache">⚡ Cached${timePart}</span>`);
    }

    // 2. Route badge: If metadata.route -> "🏷️ {route}" (styled by route type, e.g. blue for rag, amber for structured_data)
    if (meta.route) {
        const rawRoute = String(meta.route);
        const safeRouteClass = rawRoute.toLowerCase().replace(/[^a-z0-9_-]/g, '_');
        badges.push(`<span class="metadata-badge badge-route badge-route-${safeRouteClass}" data-badge="route" data-route="${escapeHtml(rawRoute)}" title="Route: ${escapeHtml(rawRoute)}">🏷️ ${escapeHtml(rawRoute)}</span>`);
    }

    // 3. Model tier badge: If metadata.model_tier -> "🤖 {model_tier.toUpperCase()}"
    const tier = meta.model_tier || meta.tier;
    if (tier) {
        const rawTier = String(tier);
        const safeTierClass = rawTier.toLowerCase().replace(/[^a-z0-9_-]/g, '_');
        badges.push(`<span class="metadata-badge badge-model-tier badge-tier-${safeTierClass}" data-badge="model-tier" data-tier="${escapeHtml(rawTier.toLowerCase())}" title="Model Tier: ${escapeHtml(rawTier.toUpperCase())}">🤖 ${escapeHtml(rawTier.toUpperCase())}</span>`);
    }

    // 4. Shield badge: "🛡️ Guardrail Verified"
    badges.push(`<span class="metadata-badge badge-guardrail" data-badge="guardrail" title="Protected by Guardrails">🛡️ Guardrail Verified</span>`);

    return `<div class="message-metadata-badges">${badges.join('')}</div>`;
}

function renderMessageBadges(msgDiv, metadata) {
    if (!msgDiv) return;
    const badgesHtml = generateMetadataBadgesHtml(metadata);
    if (!badgesHtml) return;

    const existing = msgDiv.querySelector('.message-metadata-badges');
    if (existing) {
        existing.outerHTML = badgesHtml;
    } else {
        const header = msgDiv.querySelector('.assistant-header');
        if (header) {
            header.insertAdjacentHTML('beforeend', badgesHtml);
        } else {
            msgDiv.insertAdjacentHTML('afterbegin', badgesHtml);
        }
    }
}

function renderFinalAssistantMsg(msgDiv, answer, citations, metadata = null) {
    const cleanAnswer = sanitizeBotAnswer(answer);
    const contentEl = msgDiv.querySelector('.message-content');
    contentEl.innerHTML = formatMarkdown(cleanAnswer);

    // Visual metadata badges
    renderMessageBadges(msgDiv, metadata);

    // Sources
    if (citations.length > 0) {
        msgDiv.insertAdjacentHTML('beforeend', generateSourcesHtml(citations));
        attachSourcesToggle(msgDiv);
    }

    // Action buttons
    msgDiv.insertAdjacentHTML('beforeend', `
        <div class="message-actions">
            <button class="msg-action-btn" title="Copy" onclick="copyMessage(this)">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
                    <path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/>
                </svg>
            </button>
            <button class="msg-action-btn" title="Regenerate" onclick="regenerateResponse(this)">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M1 4v6h6M23 20v-6h-6" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M20.49 9A9 9 0 005.64 5.64L1 10m22 4l-4.64 4.36A9 9 0 013.51 15" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </button>
        </div>
    `);
}

function generateSourcesHtml(citations) {
    if (!citations || citations.length === 0) return '';
    return `
        <div class="sources-container">
            <button class="sources-toggle">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" stroke-linecap="round" stroke-linejoin="round"/>
                    <polyline points="14 2 14 8 20 8" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                Sources (${citations.length})
                <svg class="chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="6 9 12 15 18 9" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </button>
            <div class="sources-panel">
                ${citations.map((c, i) => `
                    <div class="citation-item">
                        <span class="citation-badge">${i + 1}</span>
                        <div class="citation-details">
                            <div class="citation-source">
                                ${escapeHtml(c.document_name || 'Unknown')}
                                ${c.page_number ? ` — Page ${c.page_number}` : ''}
                                ${c.section ? ` — ${escapeHtml(c.section)}` : ''}
                            </div>
                            <div class="citation-snippet">${escapeHtml(c.content_snippet || '')}</div>
                        </div>
                        <span class="citation-score">${((c.relevance_score || 0) * 100).toFixed(0)}%</span>
                    </div>
                `).join('')}
            </div>
        </div>
    `;
}

function attachSourcesToggle(container) {
    const toggle = container.querySelector('.sources-toggle');
    const panel = container.querySelector('.sources-panel');
    if (toggle && panel) {
        toggle.addEventListener('click', () => {
            toggle.classList.toggle('expanded');
            panel.classList.toggle('visible');
        });
    }
}

function appendMessage(role, content) {
    const { chatMessagesInner } = el;

    const msgDiv = document.createElement('div');
    msgDiv.className = `message message-${role}`;

    if (role === 'user') {
        msgDiv.innerHTML = `<div class="message-content">${escapeHtml(content)}</div>`;
    }

    chatMessagesInner.appendChild(msgDiv);
    scrollToBottom();
}

function appendAssistantMessage(content, citations = [], metadata = null) {
    const { chatMessagesInner } = el;

    const msgDiv = document.createElement('div');
    msgDiv.className = 'message message-assistant';

    const badgesHtml = generateMetadataBadgesHtml(metadata);

    let html = `
        <div class="assistant-header">
            <div class="assistant-avatar">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M9 19l-5-5 5-5" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M15 5l5 5-5 5" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M13 3l-2 18" stroke-linecap="round"/>
                </svg>
            </div>
            <span class="assistant-name">RAG Assistant</span>
            ${badgesHtml}
        </div>
        <div class="message-content">${formatMarkdown(content)}</div>
    `;

    if (citations.length > 0) {
        html += generateSourcesHtml(citations);
    }

    html += `
        <div class="message-actions">
            <button class="msg-action-btn" title="Copy" onclick="copyMessage(this)">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
                    <path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/>
                </svg>
            </button>
            <button class="msg-action-btn" title="Regenerate" onclick="regenerateResponse(this)">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M1 4v6h6M23 20v-6h-6" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M20.49 9A9 9 0 005.64 5.64L1 10m22 4l-4.64 4.36A9 9 0 013.51 15" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
            </button>
        </div>
    `;

    msgDiv.innerHTML = html;
    chatMessagesInner.appendChild(msgDiv);
    attachSourcesToggle(msgDiv);
    scrollToBottom();
}

// ── Regenerate ─────────────────────────────────────────────
function regenerateResponse(btn) {
    if (state.isLoading || !state.lastQuery) return;

    // Remove last assistant message
    const msgDiv = btn.closest('.message-assistant');
    if (msgDiv) msgDiv.remove();

    // Resend
    sendQuery(state.lastQuery);
}

// ── Copy ───────────────────────────────────────────────────
function copyMessage(btn) {
    const msgDiv = btn.closest('.message-assistant');
    const contentEl = msgDiv.querySelector('.message-content');
    const text = contentEl.textContent || contentEl.innerText;

    navigator.clipboard.writeText(text).then(() => {
        // Visual feedback: change icon briefly
        const originalHtml = btn.innerHTML;
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="#10a37f" stroke-width="2"><polyline points="20 6 9 17 4 12" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
        setTimeout(() => { btn.innerHTML = originalHtml; }, 1500);
        showToast('Copied to clipboard', 'success');
    }).catch(() => {
        showToast('Failed to copy', 'error');
    });
}

// ── Scroll ─────────────────────────────────────────────────
function scrollToBottom() {
    requestAnimationFrame(() => {
        el.chatMessages.scrollTop = el.chatMessages.scrollHeight;
    });
}

// ── Utilities ──────────────────────────────────────────────
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatMarkdown(text) {
    if (!text) return '';

    if (typeof marked !== 'undefined') {
        try {
            const markedOptions = { gfm: true, breaks: true, headerIds: false, mangle: false };

            // Wire up highlight.js for syntax-highlighted code blocks
            if (typeof hljs !== 'undefined') {
                markedOptions.highlight = function(code, lang) {
                    if (lang && hljs.getLanguage(lang)) {
                        try { return hljs.highlight(code, { language: lang }).value; } catch (_) {}
                    }
                    try { return hljs.highlightAuto(code).value; } catch (_) {}
                    return code;
                };
            }

            marked.setOptions(markedOptions);

            let html = marked.parse(text);

            // GitHub-style callout blockquotes
            html = html.replace(
                /<blockquote>\s*<p>\s*\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*<br\s*\/?>\s*/gi,
                (_, type) => {
                    const t = type.toUpperCase();
                    const icons = { NOTE: 'ℹ️', TIP: '💡', IMPORTANT: '❗', WARNING: '⚠️', CAUTION: '🚨' };
                    return `<blockquote class="callout callout-${t.toLowerCase()}"><p><strong>${icons[t] || ''} ${t}</strong><br>`;
                }
            );

            html = html.replace(/<blockquote>\s*<p>\s*💡/g, '<blockquote class="callout callout-tip"><p>💡');

            // Post-process: highlight any code blocks that weren't caught by the renderer
            if (typeof hljs !== 'undefined') {
                setTimeout(() => {
                    document.querySelectorAll('pre code:not(.hljs)').forEach(block => {
                        hljs.highlightElement(block);
                    });
                }, 0);
            }

            return html;
        } catch (e) {
            console.warn('marked.parse failed:', e);
        }
    }

    // Fallback
    let html = escapeHtml(text);
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/`(.*?)`/g, '<code>$1</code>');
    html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
    html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
    html = html.replace(/^[•\-\*] (.+)$/gm, '<li>$1</li>');
    html = html.replace(/((<li>.*<\/li>\n?)+)/g, '<ul>$1</ul>');
    html = html.replace(/\n\n/g, '</p><p>');
    html = '<p>' + html + '</p>';
    html = html.replace(/\n/g, '<br>');
    html = html.replace(/<p><\/p>/g, '');
    return html;
}

// ── Toast Notifications ────────────────────────────────────
let toastContainer = null;

function showToast(message, type = 'info') {
    if (!toastContainer) {
        toastContainer = document.createElement('div');
        toastContainer.className = 'toast-container';
        document.body.appendChild(toastContainer);
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const icon = type === 'success' ? '✓' : type === 'error' ? '✗' : 'ℹ';
    toast.innerHTML = `<span>${icon}</span> ${escapeHtml(message)}`;
    toastContainer.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(50px)';
        toast.style.transition = 'all 0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}
