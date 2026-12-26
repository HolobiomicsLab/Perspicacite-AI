/* Database-source checkboxes in the sidebar (Valency, OpenAlex, etc.).
   The server says which ones to preselect, which ones lack a key and which ones it cannot use. */

function applyDatabaseDefaults(info) {
    document.querySelectorAll('.db-option').forEach(opt => {
        const chosen = info.default.includes(opt.dataset.db);
        opt.querySelector('input').checked = chosen;
        opt.classList.toggle('selected', chosen);
        const reason = info.unavailable[opt.dataset.db];
        if (reason) {
            opt.classList.add('missing-key');
            opt.title = `Not searched on this server: it ${reason}.`;
        } else if (info.missing_key.includes(opt.dataset.db)) {
            opt.classList.add('missing-key');
            opt.title = 'This database needs a key that is not set on this server.';
        }
    });
}

async function loadDatabaseDefaults() {
    try {
        const response = await fetch('/api/databases');
        if (response.ok) applyDatabaseDefaults(await response.json());
    } catch (error) {
        // Nothing stays selected: the server then uses its own defaults.
        console.warn('Database defaults unavailable', error);
    }
}

// Initialize database selector
function initDatabaseSelector() {
    loadDatabaseDefaults();
    const selector = document.getElementById('db-selector');
    selector.addEventListener('click', function(e) {
        const label = e.target.closest('.db-option');
        if (label) {
            const checkbox = label.querySelector('input');
            checkbox.checked = !checkbox.checked;
            label.classList.toggle('selected', checkbox.checked);
            e.preventDefault();
        }
    });
}

function toggleAllDatabases() {
    const options = document.querySelectorAll('.db-option');
    const allSelected = Array.from(options).every(opt => opt.classList.contains('selected'));
    options.forEach(opt => {
        const checkbox = opt.querySelector('input');
        checkbox.checked = !allSelected;
        opt.classList.toggle('selected', !allSelected);
    });
}

// An empty list means the server's own defaults.
function getSelectedDatabases() {
    const selected = [];
    document.querySelectorAll('.db-option.selected').forEach(opt => {
        selected.push(opt.dataset.db);
    });
    return selected;
}
