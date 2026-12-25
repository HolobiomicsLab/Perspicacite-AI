/* Search-mode dropdown (basic / advanced / profond / contradiction) and download-cap slider. */

/* Available RAG modes with labels and descriptions.
   Add "contradiction" here so it appears in the mode picker and is a valid currentMode value. */
const RAG_MODES = [
    { value: 'basic',             label: 'Quick Search',            desc: 'Fast single-pass retrieval' },
    { value: 'advanced',          label: 'Advanced (Hybrid)',        desc: 'Query expansion + BM25/vector hybrid' },
    { value: 'agentic',           label: 'Perspicacite Agentic',     desc: 'Intent-classified, tool-using agent' },
    { value: 'literature_survey', label: 'Literature Survey',        desc: 'Broad search + theme clustering' },
    { value: 'contradiction',     label: 'Contradiction',            desc: 'Agreement / disagreement across papers' },
];

function setMode(mode) {
    currentMode = mode;
    console.log('RAG Mode set to:', mode);

    // Show/hide download cap control for agentic mode
    const downloadCapControl = document.getElementById('download-cap-control');
    if (mode === 'agentic') {
        downloadCapControl.classList.add('visible');
    } else {
        downloadCapControl.classList.remove('visible');
    }
}

/**
 * Align currentMode with the mode <select>. The API body uses currentMode; the
 * dropdown is the user's source of truth. After bfcache or soft reload, browsers
 * may restore the select without firing onchange, leaving currentMode stuck at
 * the script default ('basic') while the UI still shows Agentic.
 */
function syncRagModeFromDropdown() {
    const el = document.getElementById('mode-dropdown');
    if (el && el.value) {
        setMode(el.value);
    }
}

function updateDownloadCapDisplay(value) {
    document.getElementById('download-cap-value').textContent = value;
}

/* ── Deep research, carried out by the user's agent ──────────────────────── */

/** The request to paste into the agent, with the typed question and the chosen base. */
function deepResearchRequest() {
    const typed = document.getElementById('query-input').value.trim();
    const kbNames = getAdvancedQueryOptions().kb_names || (selectedKb ? [selectedKb] : []);
    return [
        'Carry out a deep research with the Perspicacité MCP server.',
        'Follow the deep research recipe of the perspicacite-mcp skill. If the skill is not installed, '
            + 'call generate_report with mode="deep_research": the server returns the recipe.',
        kbNames.length ? `Start from the knowledge base: ${kbNames.join(', ')}.` : '',
        `Question: ${typed || '<your question>'}`,
    ].filter(Boolean).join('\n');
}

function showDeepResearchModal() {
    document.getElementById('deep-research-request').value = deepResearchRequest();
    document.getElementById('deep-research-copy').textContent = 'Copy the request';
    document.getElementById('deep-research-modal').classList.add('visible');
}

function hideDeepResearchModal() {
    document.getElementById('deep-research-modal').classList.remove('visible');
}

async function copyDeepResearchRequest() {
    const request = document.getElementById('deep-research-request');
    const button = document.getElementById('deep-research-copy');
    try {
        await navigator.clipboard.writeText(request.value);
        button.textContent = 'Copied';
    } catch (_) {
        // No clipboard outside localhost or HTTPS: select the text for a manual copy.
        request.select();
        button.textContent = 'Press Ctrl+C or ⌘C';
    }
}
