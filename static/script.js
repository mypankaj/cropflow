document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('farmForm');
    const resultsPanel = document.getElementById('resultsPanel');
    const aiLoader = document.getElementById('aiLoader');
    const aiResponse = document.getElementById('aiResponse');
    const trustSection = document.getElementById('trustSection');

    // Mobile Menu Toggle (Global)
    const mobileMenuBtn = document.getElementById('mobileMenuBtn');
    const mobileMenu = document.getElementById('mobileMenu');
    const mobileMenuClose = document.getElementById('mobileMenuClose');

    if (mobileMenuBtn && mobileMenu) {
        mobileMenuBtn.addEventListener('click', () => {
            mobileMenu.classList.add('active');
        });

        if (mobileMenuClose) {
            mobileMenuClose.addEventListener('click', (e) => {
                e.preventDefault();
                mobileMenu.classList.remove('active');
            });
        }

        // Close when clicking a link is handled by page navigation naturally
    }

    // Response Cards (Only on Home Page)
    const reasoningCard = document.getElementById('reasoningCard');
    const actionCard = document.getElementById('actionCard');
    const reasoningContent = document.getElementById('reasoningContent');
    const actionContent = document.getElementById('actionContent');

    // Analysis Elements
    const analysisPanel = document.getElementById('analysisPanel');
    const analysisContent = document.getElementById('analysisContent');
    let comparisonChart = null;

    // Only attach form listener if form exists (Home Page)
    if (form) {
        // Load persist state if available
        loadAnalysisState();

        form.addEventListener('submit', async (e) => {
            e.preventDefault();

            // 1. Show Loading State & Reset UI
            if (resultsPanel) {
                resultsPanel.classList.remove('hidden');
                resultsPanel.classList.add('fade-in');
                resultsPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
            if (aiLoader) aiLoader.classList.remove('hidden');
            if (aiResponse) aiResponse.style.display = 'none';
            if (reasoningCard) reasoningCard.classList.add('hidden');
            if (actionCard) actionCard.classList.add('hidden');
            if (analysisPanel) analysisPanel.classList.add('hidden');
            if (trustSection) trustSection.classList.add('hidden');

            // Clear previous content
            if (reasoningContent) reasoningContent.innerHTML = '';
            if (actionContent) actionContent.innerHTML = '';

            // 2. Collect Data
            const formData = new FormData(form);
            const data = {};
            formData.forEach((value, key) => {
                if (['soil_moisture_pct', 'air_temperature_c', 'soil_temperature_c', 'humidity_pct', 'rainfall_mm', 'soil_ph'].includes(key)) {
                    data[key] = parseFloat(value);
                } else {
                    data[key] = value;
                }
            });

            try {
                // 3. API Call - Include language for native language support
                const language = typeof getCurrentLanguageCode === 'function' ? getCurrentLanguageCode() : 'en';
                data.language = language;
                
                const response = await fetch('/api/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });

                if (!response.ok) throw new Error('Network response was not ok');

                const result = await response.json();

                // Save state for persistence
                saveAnalysisState(data, result);

                // 4. Update UI with Results
                updateGauges(result.ml_prediction);
                updateAI(result.llm_explanation); // ... rest of the handler continues...

                // 5. Update Comparison Chart
                if (result.ml_prediction.comparison && analysisPanel) {
                    updateComparisonChart(result.ml_prediction.comparison);
                    analysisPanel.classList.remove('hidden');
                    analysisPanel.classList.add('fade-in');
                }

                // 6. Update Weather (now comes from single API call!)
                if (result.weather) {
                    const weatherPanel = document.getElementById('weatherPanel');
                    const weatherSource = document.getElementById('weatherSource');

                    console.log('[Weather] Using weather from single API call:', result.weather);

                    if (weatherPanel) {
                        weatherPanel.classList.remove('hidden');
                        weatherPanel.classList.add('fade-in');
                    }

                    updateCurrentWeather(result.weather);
                    updateForecast(result.weather.forecast || []);

                    if (result.weather.source && weatherSource) {
                        weatherSource.textContent = result.weather.source;
                    }

                    // Update weather advice
                    if (result.weather_advice) {
                        updateWeatherAdvice(result.weather_advice);
                    }
                }

                // 7. Update Farmi chatbot context with analysis results
                updateFarmiContext(data, result.ml_prediction, result.weather, result.llm_explanation);
                
                // 8.5. Store data for PDF export and show export button
                lastAnalysisData = {
                    userInput: data,
                    mlPredictions: result.ml_prediction,
                    llmExplanation: result.llm_explanation,
                    weather: result.weather,
                    weatherAdvice: result.weather_advice
                };
                if (typeof showPdfExportSection === 'function') {
                    showPdfExportSection();
                }

                // 8. Show Trust Section
                if (trustSection) {
                    trustSection.classList.remove('hidden');
                    trustSection.classList.add('fade-in');
                }

            } catch (error) {
                console.error('Error:', error);
                if (aiLoader) aiLoader.classList.add('hidden');
                if (aiResponse) {
                    aiResponse.style.display = 'block';
                    aiResponse.innerHTML = `
                        <div class="response-card" style="border-left: 4px solid #EF5350;">
                            <div class="card-header">
                                <i class="fa-solid fa-triangle-exclamation" style="color: #EF5350;"></i>
                                <h4 style="color: #EF5350;">Connection Error</h4>
                            </div>
                            <div class="card-content">
                                <p>Unable to analyze your farm data. Please check your connection and try again.</p>
                            </div>
                        </div>
                    `;
                }
            }
        });
    }



    // Profile Management Elements
    const createProfileView = document.getElementById('createProfileView');
    const profileView = document.getElementById('profileView');
    const createProfileForm = document.getElementById('createProfileForm');
    const logoutBtn = document.getElementById('logoutBtn');

    // Initialize Profile Logic if on Profile Page
    if (createProfileView && profileView) {
        checkProfile();

        if (createProfileForm) {
            createProfileForm.addEventListener('submit', handleCreateProfile);
        }

        if (logoutBtn) {
            logoutBtn.addEventListener('click', handleLogout);
        }
    }

    // Check if user has a profile
    function checkProfile() {
        const userProfile = localStorage.getItem('cropflow_user');

        if (userProfile) {
            // User exists - Show Dashboard
            createProfileView.classList.add('hidden');
            profileView.classList.remove('hidden');
            renderProfile(JSON.parse(userProfile));
        } else {
            // No user - Show Create Form
            createProfileView.classList.remove('hidden');
            profileView.classList.add('hidden');
        }
    }

    // Handle Profile Creation
    function handleCreateProfile(e) {
        e.preventDefault();

        const formData = new FormData(createProfileForm);
        const newProfile = {
            name: formData.get('name'),
            location: formData.get('location'),
            primary_crop: formData.get('primary_crop'),
            joined_date: new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }),
            scans_count: 0,
            history: []
        };

        localStorage.setItem('cropflow_user', JSON.stringify(newProfile));
        checkProfile(); // Switch view
    }

    // Render Profile Dashboard
    function renderProfile(profile) {
        // Basic Info
        const nameEl = document.getElementById('profileName');
        const locEl = document.getElementById('profileLocation');
        const cropEl = document.getElementById('profileCrop');
        const joinedEl = document.getElementById('profileJoined');
        const scansEl = document.getElementById('profileScans');

        if (nameEl) nameEl.textContent = profile.name;
        if (locEl) locEl.textContent = profile.location;
        if (cropEl) cropEl.textContent = profile.primary_crop;
        if (joinedEl) joinedEl.textContent = profile.joined_date;
        if (scansEl) scansEl.textContent = profile.scans_count;

        // Render History
        const activityList = document.getElementById('activityList');
        if (activityList && profile.history && profile.history.length > 0) {
            activityList.innerHTML = profile.history.reverse().slice(0, 5).map(item => `
                <div class="activity-item">
                    <div class="activity-icon"><i class="fa-solid fa-seedling"></i></div>
                    <div class="activity-details">
                        <h4>${item.crop || 'Crop Analysis'}</h4>
                        <span>${item.date} • ${item.result}</span>
                    </div>
                </div>
            `).join('');
        } else if (activityList) {
            activityList.innerHTML = `
                <div class="empty-state">
                    <p>No recent analysis found.</p>
                    <a href="/" class="btn-text">Start your first scan</a>
                </div>
            `;
        }
    }

    // Handle Logout
    function handleLogout(e) {
        e.preventDefault();
        if (confirm('Are you sure you want to log out? This will clear your profile from this browser.')) {
            localStorage.removeItem('cropflow_user');
            checkProfile(); // Switch back to create view
        }
    }

    // State Persistence Functions
    function saveAnalysisState(data, result) {
        try {
            // 1. Session Storage (for immediate persistence)
            sessionStorage.setItem('cropflow_last_analysis', JSON.stringify({
                data: data,
                result: result,
                timestamp: Date.now()
            }));

            // 2. Local Storage Profile History (if profile exists)
            const userProfile = localStorage.getItem('cropflow_user');
            if (userProfile) {
                const profile = JSON.parse(userProfile);

                // Add to history
                profile.scans_count = (profile.scans_count || 0) + 1;
                profile.history.push({
                    date: new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
                    crop: data.crop_type || 'Unknown Crop',
                    result: `Moisture: ${result.ml_prediction.soil_moisture_pct || data.soil_moisture_pct}%`,
                    id: Date.now()
                });

                localStorage.setItem('cropflow_user', JSON.stringify(profile));
                console.log('Analysis saved to profile history');
            }

        } catch (e) {
            console.warn('Failed to save state:', e);
        }
    }

    function loadAnalysisState() {
        try {
            const saved = sessionStorage.getItem('cropflow_last_analysis');
            if (!saved) return;

            const state = JSON.parse(saved);
            const { data, result } = state;

            // 1. Repopulate Form
            Object.keys(data).forEach(key => {
                const input = form.elements[key];
                if (input) {
                    input.value = data[key];
                }
            });

            // 2. Restore UI State
            if (resultsPanel) {
                resultsPanel.classList.remove('hidden');
                resultsPanel.classList.add('fade-in');
            }
            if (aiLoader) aiLoader.classList.add('hidden');
            if (aiResponse) aiResponse.style.display = 'flex';

            // 3. Update Visuals
            updateGauges(result.ml_prediction);
            updateAI(result.llm_explanation);

            if (result.ml_prediction.comparison && analysisPanel) {
                updateComparisonChart(result.ml_prediction.comparison);
                analysisPanel.classList.remove('hidden');
                analysisPanel.classList.add('fade-in');
            }

            if (result.weather) {
                const weatherPanel = document.getElementById('weatherPanel');
                if (weatherPanel) {
                    weatherPanel.classList.remove('hidden');
                    weatherPanel.classList.add('fade-in');
                }
                updateCurrentWeather(result.weather);
                updateForecast(result.weather.forecast || []);
                if (result.weather_advice) {
                    updateWeatherAdvice(result.weather_advice);
                }
            }

            if (trustSection) {
                trustSection.classList.remove('hidden');
                trustSection.classList.add('fade-in');
            }

            // Restore Chat Context
            updateFarmiContext(data, result.ml_prediction, result.weather, result.llm_explanation);
                
                // 8.5. Store data for PDF export and show export button
                lastAnalysisData = {
                    userInput: data,
                    mlPredictions: result.ml_prediction,
                    llmExplanation: result.llm_explanation,
                    weather: result.weather,
                    weatherAdvice: result.weather_advice
                };
                if (typeof showPdfExportSection === 'function') {
                    showPdfExportSection();
                }

        } catch (e) {
            console.error('Failed to load state:', e);
            sessionStorage.removeItem('cropflow_last_analysis'); // Clear invalid state
        }
    }

    function updateGauges(predictions) {
        const valMap = {
            'LOW': { pct: '25%', class: 'fill-low', text: 'text-low' },
            'MEDIUM': { pct: '50%', class: 'fill-medium', text: 'text-medium' },
            'HIGH': { pct: '75%', class: 'fill-high', text: 'text-high' },
            'MODERATE': { pct: '50%', class: 'fill-medium', text: 'text-medium' }
        };

        function setGauge(type, level) {
            const gaugeBar = document.getElementById(`${type}Gauge`);
            const valText = document.getElementById(`${type}Val`);

            gaugeBar.className = 'gauge-fill';
            valText.className = 'gauge-value';

            const config = valMap[level.toUpperCase()];

            if (config) {
                setTimeout(() => {
                    gaugeBar.style.width = config.pct;
                    gaugeBar.classList.add(config.class);
                    valText.classList.add(config.text);
                    valText.textContent = level;
                }, 100);
            } else {
                valText.textContent = level;
            }
        }

        // Reset widths first for animation effect
        ['water', 'fert', 'stress'].forEach(t => {
            document.getElementById(`${t}Gauge`).style.width = '0%';
        });

        // Trigger updates with staggered animation
        setTimeout(() => setGauge('water', predictions.water_requirement), 100);
        setTimeout(() => setGauge('fert', predictions.fertilizer_requirement), 300);
        setTimeout(() => setGauge('stress', predictions.crop_stress), 500);
    }

    function updateAI(explanation) {
        aiLoader.classList.add('hidden');
        aiResponse.style.display = 'flex';

        // Update Source Badge
        const poweredBy = document.querySelector('.ai-status');
        if (explanation.source) {
            const isReal = explanation.source.includes('Gemini');
            const color = isReal ? '#43A047' : '#FFA726';
            poweredBy.innerHTML = `<span class="status-dot" style="background:${color};"></span> ${explanation.source}`;
        }

        // Process Analysis (Deep Dive)
        if (explanation.analysis) {
            analysisContent.innerHTML = formatAnalysisContent(explanation.analysis);
        } else {
            analysisContent.innerHTML = "<p>No detailed analysis available.</p>";
        }

        // Build the AI Response with collapsible sections
        let fullHTML = '';

        // Section 1: What's Happening (from reasoning)
        if (explanation.reasoning) {
            const cleanText = cleanLLMText(explanation.reasoning);
            const lines = cleanText.split('\n').filter(line => line.trim().length > 0);

            fullHTML += buildCollapsibleSection(
                'whats-happening',
                "💡 What's Happening",
                lines,
                'reasoning'
            );
        }

        // Section 2: What This Means (extract from raw if available)
        // Try to extract "What this means" section from raw response
        const rawText = explanation.raw_response || '';
        const meansMatch = rawText.match(/what this means[^:]*:(.*?)(?=what you should|$)/is);
        if (meansMatch) {
            const meansText = cleanLLMText(meansMatch[1]);
            const lines = meansText.split('\n').filter(line => line.trim().length > 0);
            if (lines.length > 0) {
                fullHTML += buildCollapsibleSection(
                    'what-means',
                    "📋 What This Means",
                    lines,
                    'info'
                );
            }
        }

        // Section 3: What You Should Do Today (from answer)
        if (explanation.answer) {
            const cleanText = cleanLLMText(explanation.answer);
            const lines = cleanText.split('\n').filter(line => line.trim().length > 0);

            fullHTML += buildCollapsibleSection(
                'what-to-do',
                "✅ What You Should Do Today",
                lines,
                'action'
            );

            // Add confidence if present
            const confidenceMatch = cleanText.match(/confidence[:\s]*(high|medium|low)/i);
            if (confidenceMatch) {
                const confidence = confidenceMatch[1].toUpperCase();
                const confidenceColor = confidence === 'HIGH' ? '#43A047' : confidence === 'MEDIUM' ? '#FFA726' : '#EF5350';
                fullHTML += `
                    <div class="confidence-badge" style="margin-top: 1rem; padding: 0.75rem 1rem; background: linear-gradient(135deg, ${confidenceColor}15, ${confidenceColor}08); border: 1px solid ${confidenceColor}40; border-radius: 8px; display: flex; align-items: center; gap: 0.5rem;">
                        <span style="font-weight: 600; color: ${confidenceColor};">Confidence: ${confidence}</span>
                    </div>
                `;
            }
        }

        // If no structured content, show fallback
        if (!fullHTML) {
            fullHTML = `<div class="advisor-section"><p>${explanation.raw_response || "Analysis complete. Your farm conditions look good!"}</p></div>`;
        }

        // Inject into response container (replaces reasoningCard and actionCard)
        reasoningCard.classList.add('hidden');
        actionCard.classList.add('hidden');

        // Create a new container for our structured response
        let advisorContainer = document.getElementById('advisorStructuredContent');
        if (!advisorContainer) {
            advisorContainer = document.createElement('div');
            advisorContainer.id = 'advisorStructuredContent';
            aiResponse.appendChild(advisorContainer);
        }
        advisorContainer.innerHTML = fullHTML;
        advisorContainer.classList.add('fade-in');
    }

    // Helper: Clean LLM text - remove asterisks, bullets, extra formatting
    function cleanLLMText(text) {
        return text
            .replace(/\*\*/g, '')           // Remove **
            .replace(/^\s*\*\s*/gm, '')     // Remove "* " at start of lines
            .replace(/•\s*/g, '')           // Remove bullet points
            .replace(/✓\s*/g, '')           // Remove checkmarks (we'll add our own)
            .replace(/^\s*-\s*/gm, '')      // Remove "- " at start of lines
            .replace(/SITUATION:\s*/gi, '') // Remove labels
            .replace(/KEY INSIGHT:\s*/gi, '')
            .replace(/PRIORITY:\s*/gi, '')
            .replace(/TODAY'S ACTIONS:\s*/gi, '')
            .replace(/CONFIDENCE:\s*\w+/gi, '') // Remove confidence line (handled separately)
            .trim();
    }

    // Helper: Build a collapsible section
    function buildCollapsibleSection(id, title, lines, type) {
        const iconMap = {
            'reasoning': '💡',
            'info': '📋',
            'action': '✅'
        };
        const colorMap = {
            'reasoning': 'var(--green-primary)',
            'info': 'var(--sky-accent)',
            'action': 'var(--success)'
        };

        let listHTML = '<ul class="advisor-list">';
        lines.forEach(line => {
            const cleanLine = line.trim();
            if (cleanLine) {
                listHTML += `<li>${cleanLine}</li>`;
            }
        });
        listHTML += '</ul>';

        return `
            <div class="advisor-section" data-type="${type}">
                <div class="advisor-section-header" onclick="toggleAdvisorSection('${id}')" style="border-left: 4px solid ${colorMap[type] || 'var(--green-primary)'};">
                    <span class="advisor-title">${title}</span>
                    <span class="advisor-toggle" id="${id}-toggle">▼</span>
                </div>
                <div class="advisor-section-content" id="${id}">
                    ${listHTML}
                </div>
            </div>
        `;
    }



    function formatAnalysisContent(text) {
        // Define the 6 parameters we're looking for
        const mainParameters = [
            { name: 'Soil Moisture', icon: '💧', patterns: ['soil moisture', 'soilmoisture'] },
            { name: 'Air Temperature', icon: '🌡️', patterns: ['air temperature', 'air temp', 'airtemperature'] },
            { name: 'Soil Temperature', icon: '🌱', patterns: ['soil temperature', 'soil temp', 'soiltemperature'] },
            { name: 'Humidity', icon: '💨', patterns: ['humidity'] },
            { name: 'Rainfall', icon: '🌧️', patterns: ['rainfall', 'rain fall', 'rain'] },
            { name: 'Soil pH', icon: '⚗️', patterns: ['soil ph', 'soilph', 'ph level', 'ph:'] }
        ];

        // Clean the text
        let cleanText = text
            .replace(/\*\*/g, '')
            .replace(/^\s*\*\s*/gm, '')
            .replace(/•\s*/g, '')
            .trim();

        // Split into lines
        const lines = cleanText.split('\n');
        const sections = [];
        let currentParam = null;
        let currentContent = [];
        let overviewContent = [];

        lines.forEach(line => {
            const trimmedLine = line.trim();
            if (!trimmedLine) return;

            const lowerLine = trimmedLine.toLowerCase();

            // Check if this line contains any parameter name
            let matchedParam = null;
            for (const param of mainParameters) {
                for (const pattern of param.patterns) {
                    // Check if the line CONTAINS the pattern near the start (within first 30 chars)
                    const idx = lowerLine.indexOf(pattern);
                    if (idx >= 0 && idx < 30) {
                        matchedParam = param;
                        break;
                    }
                }
                if (matchedParam) break;
            }

            if (matchedParam) {
                // Save previous section
                if (currentParam && currentContent.length > 0) {
                    sections.push({
                        title: currentParam.name,
                        icon: currentParam.icon,
                        content: currentContent.join('<br>')
                    });
                } else if (!currentParam && currentContent.length > 0) {
                    overviewContent = currentContent;
                }

                currentParam = matchedParam;
                // Extract content after the parameter name
                const afterParam = trimmedLine.replace(new RegExp(matchedParam.patterns.join('|'), 'gi'), '').replace(/^[\s:]+/, '').trim();
                currentContent = afterParam ? [afterParam] : [];
            } else if (currentParam) {
                currentContent.push(trimmedLine);
            } else {
                overviewContent.push(trimmedLine);
            }
        });

        // Don't forget last section
        if (currentParam && currentContent.length > 0) {
            sections.push({
                title: currentParam.name,
                icon: currentParam.icon,
                content: currentContent.join('<br>')
            });
        }

        // Add overview if exists and we have other sections
        if (overviewContent.length > 0 && sections.length > 0) {
            sections.unshift({
                title: 'Overview',
                icon: '📋',
                content: overviewContent.join('<br>')
            });
        }

        // If no sections found, show raw text
        if (sections.length === 0) {
            return `<div class="analysis-text">${cleanText.replace(/\n/g, '<br>')}</div>`;
        }

        // Build collapsible HTML
        let html = '';
        sections.forEach((section, index) => {
            const sectionId = `deep-analysis-${index}`;
            html += `
                <div class="analysis-section">
                    <div class="analysis-section-header" onclick="toggleAnalysisSection('${sectionId}')">
                        <span class="section-icon">${section.icon}</span>
                        <span class="section-title">${section.title}</span>
                        <span class="section-toggle" id="${sectionId}-toggle">▼</span>
                    </div>
                    <div class="analysis-section-content" id="${sectionId}">
                        <div class="analysis-content-text">${section.content}</div>
                    </div>
                </div>
            `;
        });

        return html;
    }




    function updateComparisonChart(data) {
        const ctx = document.getElementById('comparisonChart').getContext('2d');

        // Destroy existing chart if it exists
        if (comparisonChart) {
            comparisonChart.destroy();
        }

        const idealValues = data.ideal;
        const actualValues = data.actual;

        const metrics = ['soil_moisture_pct', 'air_temperature_c', 'soil_temperature_c', 'humidity_pct', 'rainfall_mm', 'soil_ph'];
        const displayLabels = ['Moisture', 'Air Temp', 'Soil Temp', 'Humidity', 'Rainfall', 'pH'];

        // Get actual and ideal values for bar chart
        const actualData = metrics.map(m => actualValues[m] || 0);
        const idealData = metrics.map(m => idealValues[m] || 0);

        // Use horizontal bar chart instead of radar
        comparisonChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: displayLabels,
                datasets: [
                    {
                        label: 'Your Farm',
                        data: actualData,
                        backgroundColor: 'rgba(46, 125, 50, 0.7)',
                        borderColor: '#2E7D32',
                        borderWidth: 2,
                        borderRadius: 4,
                        barPercentage: 0.6,
                    },
                    {
                        label: 'Ideal',
                        data: idealData,
                        backgroundColor: 'rgba(144, 202, 249, 0.7)',
                        borderColor: '#1976D2',
                        borderWidth: 2,
                        borderRadius: 4,
                        barPercentage: 0.6,
                    }
                ]
            },
            options: {
                indexAxis: 'y', // Horizontal bars
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            color: '#37474F',
                            font: {
                                family: 'Inter',
                                size: 12
                            },
                            usePointStyle: true,
                            pointStyle: 'rect'
                        }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(55, 71, 79, 0.9)',
                        titleFont: { family: 'Inter', weight: '600' },
                        bodyFont: { family: 'Inter' },
                        cornerRadius: 8,
                        padding: 12
                    }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(200, 230, 201, 0.5)'
                        },
                        ticks: {
                            color: '#78909C',
                            font: { family: 'Inter' }
                        }
                    },
                    y: {
                        grid: {
                            display: false
                        },
                        ticks: {
                            color: '#5D4037',
                            font: {
                                family: 'Inter',
                                weight: '500'
                            }
                        }
                    }
                }
            }
        });
    }
});

// Accordion Toggle Function
function toggleAccordion(header) {
    const card = header.closest('.accordion-card');
    card.classList.toggle('collapsed');

    // Smooth animation feedback
    header.style.transform = 'scale(0.98)';
    setTimeout(() => {
        header.style.transform = 'scale(1)';
    }, 150);
}

// Toggle Analysis Section (for individual parameter sections)
function toggleAnalysisSection(sectionId) {
    const content = document.getElementById(sectionId);
    const toggle = document.getElementById(sectionId + '-toggle');

    if (content.classList.contains('collapsed')) {
        content.classList.remove('collapsed');
        toggle.textContent = '▼';
    } else {
        content.classList.add('collapsed');
        toggle.textContent = '▶';
    }
}

// Toggle Advisor Section (for CropFlow Advisor collapsible cards)
function toggleAdvisorSection(sectionId) {
    const content = document.getElementById(sectionId);
    const toggle = document.getElementById(sectionId + '-toggle');

    if (content.classList.contains('collapsed')) {
        content.classList.remove('collapsed');
        toggle.textContent = '▼';
        toggle.style.transform = 'rotate(0deg)';
    } else {
        content.classList.add('collapsed');
        toggle.textContent = '▶';
        toggle.style.transform = 'rotate(-90deg)';
    }
}

// =============================================================================
// WEATHER FUNCTIONS (NEW)
// =============================================================================

// Weather icon mapping
const weatherIcons = {
    'clear': 'fa-sun',
    'sunny': 'fa-sun',
    'partly cloudy': 'fa-cloud-sun',
    'cloudy': 'fa-cloud',
    'overcast': 'fa-cloud',
    'rainy': 'fa-cloud-rain',
    'rain': 'fa-cloud-rain',
    'stormy': 'fa-cloud-bolt',
    'thunderstorm': 'fa-cloud-bolt',
    'foggy': 'fa-smog',
    'fog': 'fa-smog',
    'mist': 'fa-smog',
    'haze': 'fa-smog',
    'default': 'fa-cloud-sun'
};

// Get weather icon class based on condition
function getWeatherIcon(condition) {
    const lowerCondition = (condition || '').toLowerCase();
    for (const [key, icon] of Object.entries(weatherIcons)) {
        if (lowerCondition.includes(key)) {
            return icon;
        }
    }
    return weatherIcons.default;
}

// Fetch weather data from API
async function fetchWeather(farmData) {
    const weatherPanel = document.getElementById('weatherPanel');
    const weatherSource = document.getElementById('weatherSource');

    console.log('[Weather] Fetching weather for:', farmData.state || 'Punjab');

    try {
        const response = await fetch('/api/weather', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                state: farmData.state || 'Punjab',
                farm_data: farmData
            })
        });

        console.log('[Weather] Response status:', response.status);

        if (!response.ok) {
            throw new Error(`Weather API error: ${response.status}`);
        }

        const result = await response.json();
        console.log('[Weather] Result:', result);

        // Show weather panel
        weatherPanel.classList.remove('hidden');
        weatherPanel.classList.add('fade-in');

        // Update UI
        if (result.weather) {
            updateCurrentWeather(result.weather);
            updateForecast(result.weather.forecast || []);
            if (result.weather.source) {
                weatherSource.textContent = result.weather.source;
            }
        }

        if (result.advice) {
            updateWeatherAdvice(result.advice);
        }

    } catch (error) {
        console.error('[Weather] Error:', error);
        // Still show panel with fallback/error message
        if (weatherPanel) {
            weatherPanel.classList.remove('hidden');
            weatherSource.textContent = 'Connection Error';
        }
    }
}

// Update current weather display
function updateCurrentWeather(weather) {
    const current = weather.current || {};

    // Update temperature
    document.getElementById('currentTemp').textContent = current.temperature || '--';

    // Update condition
    document.getElementById('currentCondition').textContent = current.condition || 'Unknown';

    // Update icon
    const iconEl = document.querySelector('#weatherIconLarge i');
    iconEl.className = `fa-solid ${getWeatherIcon(current.condition)}`;

    // Update details
    document.getElementById('currentHumidity').textContent = `${current.humidity || '--'}%`;
    document.getElementById('currentWind').textContent = `${current.wind || '--'} km/h`;
    document.getElementById('currentRain').textContent = `${current.rainfall_chance || '--'}%`;

    // Update location
    document.querySelector('#weatherLocation span').textContent = weather.location || '--';
}

// Update 4-day forecast
function updateForecast(forecast) {
    const forecastGrid = document.getElementById('forecastGrid');
    forecastGrid.innerHTML = '';

    forecast.slice(0, 4).forEach(day => {
        const card = document.createElement('div');
        card.className = 'forecast-card';

        const rainClass = day.rain_chance > 50 ? 'high-rain' : day.rain_chance > 25 ? 'medium-rain' : 'low-rain';

        card.innerHTML = `
            <div class="forecast-day">${day.day || 'Day'}</div>
            <div class="forecast-icon">
                <i class="fa-solid ${getWeatherIcon(day.condition)}"></i>
            </div>
            <div class="forecast-temp">
                <span class="temp-high">${day.high || '--'}°</span>
                <span class="temp-low">${day.low || '--'}°</span>
            </div>
            <div class="forecast-condition">${day.condition || 'Clear'}</div>
            <div class="forecast-rain ${rainClass}">
                <i class="fa-solid fa-droplet"></i> ${day.rain_chance || 0}%
            </div>
        `;

        forecastGrid.appendChild(card);
    });

    // If no forecast data, show placeholder
    if (forecast.length === 0) {
        forecastGrid.innerHTML = '<p class="placeholder-text">Forecast data unavailable</p>';
    }
}

// Update weather advice section
// Update weather advice section
function updateWeatherAdvice(advice) {
    // Helper to parse bold syntax
    const parseMarkdown = (text) => {
        if (!text) return '';
        return text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    };

    // Update impact
    const impactSection = document.getElementById('weatherImpact');
    if (advice.impact) {
        impactSection.querySelector('p').innerHTML = parseMarkdown(advice.impact);
        impactSection.querySelector('p').classList.remove('placeholder-text');
    }

    // Update recommendations
    const recsSection = document.getElementById('weatherRecommendations');
    const recsList = recsSection.querySelector('.recommendations-list');
    if (advice.recommendations) {
        const lines = advice.recommendations.split('\n').filter(l => l.trim());
        recsList.innerHTML = lines.map(line => {
            const cleanLine = line.replace(/^[✓•\-]\s*/, '').trim();
            // Parse for bold text within each line
            const formattedLine = parseMarkdown(cleanLine);
            return `<div class="rec-item"><i class="fa-solid fa-check-circle"></i> ${formattedLine}</div>`;
        }).join('');
    } else {
        recsList.innerHTML = '<p class="placeholder-text">Recommendations loading...</p>';
    }

    // Update warning
    const warningSection = document.getElementById('weatherWarning');
    if (advice.warning && !advice.warning.toLowerCase().includes('no immediate')) {
        warningSection.querySelector('p').innerHTML = parseMarkdown(advice.warning);
        warningSection.classList.remove('hidden');
    } else {
        warningSection.classList.add('hidden');
    }
}

// =============================================================================
// FARMI CHATBOT FUNCTIONS
// =============================================================================

// Store current analysis context for Farmi
let farmiContext = {
    hasAnalysis: false,
    userName: null,  // Store user name from profile
    userInput: null,
    mlPredictions: null,
    weather: null,
    llmExplanation: null
};

// Initialize Farmi greeting based on user profile
function initializeFarmiGreeting() {
    const userProfile = localStorage.getItem('cropflow_user');
    const greetingEl = document.getElementById('farmiGreeting');

    if (userProfile && greetingEl) {
        const profile = JSON.parse(userProfile);
        if (profile.name) {
            farmiContext.userName = profile.name;
            // Get first name only
            const firstName = profile.name.split(' ')[0];
            greetingEl.textContent = `Hello, ${firstName}!`;
        }
    }
}

// Call on page load
document.addEventListener('DOMContentLoaded', initializeFarmiGreeting);


// Toggle Farmi chat window
function toggleFarmiChat() {
    const chatWindow = document.getElementById('farmiChatWindow');
    const chatButton = document.getElementById('farmiChatButton');

    if (chatWindow.classList.contains('hidden')) {
        chatWindow.classList.remove('hidden');
        chatButton.style.display = 'none';
        document.getElementById('farmiInput').focus();
    } else {
        chatWindow.classList.add('hidden');
        chatButton.style.display = 'flex';
    }
}

// Send user message to Farmi
async function sendFarmiMessage() {
    const input = document.getElementById('farmiInput');
    const message = input.value.trim();

    if (!message) return;

    // Clear input
    input.value = '';

    // Add user message to chat
    addFarmiMessage(message, 'user');

    // Show typing indicator
    showFarmiTyping(true);

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                user_name: farmiContext.userName,
                language: typeof getCurrentLanguageCode === 'function' ? getCurrentLanguageCode() : 'en',  // Pass user name to backend
                context: farmiContext.hasAnalysis ? {
                    user_input: farmiContext.userInput,
                    ml_predictions: farmiContext.mlPredictions,
                    weather: farmiContext.weather,
                    llm_explanation: farmiContext.llmExplanation
                } : null
            })
        });

        const result = await response.json();

        // Hide typing indicator
        showFarmiTyping(false);

        // Add Farmi's response
        addFarmiMessage(result.response, 'bot');

        // Update quick actions if context changed
        if (result.has_context !== farmiContext.hasAnalysis) {
            updateQuickActions(result.has_context);
        }

    } catch (error) {
        console.error('[Farmi] Error:', error);
        showFarmiTyping(false);
        addFarmiMessage("Sorry, I'm having trouble connecting. Please try again!", 'bot');
    }
}

// Send quick action message
function sendQuickAction(actionId) {
    const actions = {
        'schemes': 'Tell me about farming schemes available for Indian farmers like PM-KISAN, PMFBY, and Kisan Credit Card',
        'tips': 'Give me some practical farming tips for this season',
        'analyze': 'How can I analyze my farm using this app?',
        'crops': 'Which crops are good to grow in December/January season in India?',
        'explain': 'Explain my farm analysis in simple terms',
        'irrigation': 'What should I do for irrigation based on my analysis?',
        'fertilizer': 'What fertilizer should I apply based on my farm conditions?',
        'weather': 'How will the weather affect my crops?'
    };

    const message = actions[actionId] || 'Tell me more about farming';
    document.getElementById('farmiInput').value = message;
    sendFarmiMessage();
}

// Add message to chat
function addFarmiMessage(text, type) {
    const messagesContainer = document.getElementById('farmiMessages');

    const messageDiv = document.createElement('div');
    messageDiv.className = `farmi-message ${type}`;

    // Format message with markdown-like support
    const formattedText = formatFarmiMessage(text);

    if (type === 'bot') {
        messageDiv.innerHTML = `
            <div class="message-avatar">🌾</div>
            <div class="message-content">${formattedText}</div>
        `;
    } else {
        messageDiv.innerHTML = `
            <div class="message-avatar">👤</div>
            <div class="message-content"><p>${text}</p></div>
        `;
    }

    messagesContainer.appendChild(messageDiv);

    // Scroll to bottom
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// Format Farmi's message (simple markdown support)
function formatFarmiMessage(text) {
    // Convert **bold** to <strong>
    text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // Convert *text* (single asterisk emphasis) to <strong>
    text = text.replace(/\*(.*?)\*/g, '<strong>$1</strong>');

    // Convert lines starting with * to bullet points
    text = text.replace(/^\*\s+/gm, '• ');

    // Convert bullet points - and •
    text = text.replace(/^[\-•]\s/gm, '• ');

    // Convert numbered lists (1. 2. 3.)
    text = text.replace(/^\d+\.\s/gm, (match) => `${match}`);

    // Split into paragraphs
    const paragraphs = text.split('\n\n').filter(p => p.trim());

    if (paragraphs.length === 1) {
        // Single paragraph - convert line breaks
        const lines = text.split('\n').filter(l => l.trim());
        return lines.map(line => `<p>${line}</p>`).join('');
    }

    return paragraphs.map(p => {
        const lines = p.split('\n').filter(l => l.trim());
        if (lines.length === 1) {
            return `<p>${lines[0]}</p>`;
        }
        // Check if it's a list
        if (lines.every(l => l.trim().startsWith('•') || l.trim().startsWith('-') || l.trim().startsWith('✅'))) {
            return `<ul>${lines.map(l => `<li>${l.replace(/^[•\-✅]\s*/, '')}</li>`).join('')}</ul>`;
        }
        return lines.map(l => `<p>${l}</p>`).join('');
    }).join('');
}

// Show/hide typing indicator
function showFarmiTyping(show) {
    const typingIndicator = document.getElementById('farmiTyping');
    if (show) {
        typingIndicator.classList.remove('hidden');
    } else {
        typingIndicator.classList.add('hidden');
    }

    // Scroll to bottom
    const messagesContainer = document.getElementById('farmiMessages');
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

// Update Farmi's context after analysis
function updateFarmiContext(userInput, mlPredictions, weather, llmExplanation) {
    farmiContext = {
        hasAnalysis: true,
        userInput: userInput,
        mlPredictions: mlPredictions,
        weather: weather,
        llmExplanation: llmExplanation
    };

    // Update quick action buttons
    updateQuickActions(true);

    // Update server context
    fetch('/api/chat/context', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            user_input: userInput,
            ml_predictions: mlPredictions,
            weather: weather,
            llm_explanation: llmExplanation
        })
    }).catch(err => console.log('[Farmi] Context update error:', err));

    console.log('[Farmi] Context updated with analysis data');
}

// Update quick action buttons based on context
function updateQuickActions(hasAnalysis) {
    const actionsContainer = document.getElementById('farmiQuickActions');

    if (hasAnalysis) {
        // Show context-aware actions
        actionsContainer.innerHTML = `
            <button class="quick-action-btn" onclick="sendQuickAction('explain')">
                <i class="fa-solid fa-chart-line"></i> My Analysis
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('irrigation')">
                <i class="fa-solid fa-droplet"></i> Irrigation
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('fertilizer')">
                <i class="fa-solid fa-flask"></i> Fertilizer
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('weather')">
                <i class="fa-solid fa-cloud-sun"></i> Weather
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('schemes')">
                <i class="fa-solid fa-file-invoice"></i> Schemes
            </button>
        `;
    } else {
        // Show pre-analysis actions
        actionsContainer.innerHTML = `
            <button class="quick-action-btn" onclick="sendQuickAction('schemes')">
                <i class="fa-solid fa-file-invoice"></i> Govt Schemes
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('tips')">
                <i class="fa-solid fa-lightbulb"></i> Farming Tips
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('analyze')">
                <i class="fa-solid fa-chart-line"></i> How to Analyze
            </button>
            <button class="quick-action-btn" onclick="sendQuickAction('crops')">
                <i class="fa-solid fa-seedling"></i> Crop Selection
            </button>
        `;
    }
}

// =============================================================================
// LANGUAGE SELECTOR FUNCTIONS
// =============================================================================

// Current language (stored in localStorage)
let currentLanguage = {
    code: 'en',
    name: 'English'
};

// Language configuration with full names
const LANGUAGES = {
    'en': { name: 'English', nativeName: 'English' },
    'hi': { name: 'Hindi', nativeName: '??' },
    'mr': { name: 'Marathi', nativeName: '???' },
    'ta': { name: 'Tamil', nativeName: '???' },
    'te': { name: 'Telugu', nativeName: '???' },
    'bn': { name: 'Bengali', nativeName: '??' },
    'gu': { name: 'Gujarati', nativeName: '????' },
    'kn': { name: 'Kannada', nativeName: '????' },
    'ml': { name: 'Malayalam', nativeName: '????' },
    'pa': { name: 'Punjabi', nativeName: '???' },
    'or': { name: 'Odia', nativeName: '???' }
};

// Initialize language from localStorage on page load
function initializeLanguage() {
    const savedLang = localStorage.getItem('cropflow_language');
    if (savedLang) {
        try {
            currentLanguage = JSON.parse(savedLang);
            updateLanguageUI(currentLanguage.code, currentLanguage.name);
        } catch (e) {
            console.log('[Language] Error parsing saved language, using default');
        }
    }
}

// Toggle language dropdown visibility
function toggleLanguageDropdown() {
    const selector = document.getElementById('languageSelector');
    selector.classList.toggle('open');
}

// Close dropdown when clicking outside
document.addEventListener('click', function(e) {
    const selector = document.getElementById('languageSelector');
    if (selector && !selector.contains(e.target)) {
        selector.classList.remove('open');
    }
});

// Set language and save to localStorage
function setLanguage(code, nativeName) {
    currentLanguage = { code, name: nativeName };
    localStorage.setItem('cropflow_language', JSON.stringify(currentLanguage));
    updateLanguageUI(code, nativeName);
    
    // Close dropdown
    document.getElementById('languageSelector').classList.remove('open');
    
    console.log('[Language] Set to:', code, nativeName);
}

// Update UI to reflect selected language
function updateLanguageUI(code, name) {
    // Update button text
    const langNameEl = document.getElementById('currentLangName');
    if (langNameEl) {
        langNameEl.textContent = name;
    }
    
    // Update active state in dropdown
    document.querySelectorAll('.lang-option').forEach(opt => {
        opt.classList.remove('active');
        if (opt.dataset.lang === code) {
            opt.classList.add('active');
        }
    });
}

// Get current language code for API calls
function getCurrentLanguageCode() {
    return currentLanguage.code || 'en';
}

// Get language name for display
function getCurrentLanguageName() {
    const lang = LANGUAGES[currentLanguage.code];
    return lang ? lang.name : 'English';
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', initializeLanguage);




// =============================================================================
// PDF EXPORT FUNCTION
// =============================================================================

let lastAnalysisData = null;

function showPdfExportSection() {
    const section = document.getElementById('pdfExportSection');
    if (section) section.classList.remove('hidden');
}

function sanitizeText(text) {
    if (!text) return 'N/A';
    return String(text)
        .replace(/\*\*/g, '')
        .replace(/\*/g, '')
        .replace(/[^\x00-\x7F]/g, '')
        .replace(/\s+/g, ' ')
        .trim() || 'N/A';
}

async function generatePDFReport() {
    const jsPDF = window.jspdf ? window.jspdf.jsPDF : null;
    if (!jsPDF) {
        alert('PDF library not loaded. Please refresh the page.');
        return;
    }
    
    if (!lastAnalysisData) {
        alert('No analysis data available. Please run an analysis first.');
        return;
    }
    
    const btn = document.querySelector('.pdf-export-btn');
    const originalContent = btn.innerHTML;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating...';
    btn.classList.add('generating');
    
    try {
        const doc = new jsPDF('p', 'mm', 'a4');
        const pageWidth = doc.internal.pageSize.getWidth();
        const pageHeight = doc.internal.pageSize.getHeight();
        const margin = 15;
        let yPos = margin;
        
        const green = [46, 125, 50];
        const dark = [33, 37, 41];
        const muted = [108, 117, 125];
        
        // Header
        doc.setFillColor(...green);
        doc.rect(0, 0, pageWidth, 35, 'F');
        doc.setTextColor(255, 255, 255);
        doc.setFontSize(24);
        doc.setFont('helvetica', 'bold');
        doc.text('CropFlow', margin, 20);
        doc.setFontSize(10);
        doc.setFont('helvetica', 'normal');
        doc.text('Smart Farming Companion', margin, 28);
        
        const now = new Date();
        const dateStr = now.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' });
        const timeStr = now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
        doc.text('Report Generated: ' + dateStr + ' at ' + timeStr, pageWidth - margin, 20, { align: 'right' });
        
        yPos = 45;
        
        // Title
        doc.setTextColor(...green);
        doc.setFontSize(18);
        doc.setFont('helvetica', 'bold');
        doc.text('Farm Analysis Report', margin, yPos);
        yPos += 10;
        doc.setDrawColor(...green);
        doc.line(margin, yPos, pageWidth - margin, yPos);
        yPos += 10;
        
        // User Input
        doc.setTextColor(...green);
        doc.setFontSize(14);
        doc.setFont('helvetica', 'bold');
        doc.text('Farm Details (User Input)', margin, yPos);
        yPos += 8;
        
        const input = lastAnalysisData.userInput || {};
        doc.setTextColor(...dark);
        doc.setFontSize(10);
        doc.setFont('helvetica', 'normal');
        
        const fields = [
            ['Crop Type', String(input.crop_type || 'N/A')],
            ['Season', String(input.season || 'N/A')],
            ['Growth Stage', String(input.growth_stage || 'N/A')],
            ['State', String(input.state || 'N/A')],
            ['Soil Type', String(input.soil_type || 'N/A')],
            ['Irrigation', String(input.irrigation_type || 'N/A')],
            ['Soil Moisture', String(input.soil_moisture_pct || 'N/A') + '%'],
            ['Air Temperature', String(input.air_temperature_c || 'N/A') + 'C'],
            ['Humidity', String(input.humidity_pct || 'N/A') + '%'],
            ['Soil pH', String(input.soil_ph || 'N/A')],
            ['Rainfall', String(input.rainfall_mm || 'N/A') + ' mm']
        ];
        
        fields.forEach((f, i) => {
            const x = i < 6 ? margin : pageWidth/2;
            const y = yPos + (i < 6 ? i * 5 : (i-6) * 5);
            doc.setFont('helvetica', 'bold');
            doc.text(f[0] + ':', x, y);
            doc.setFont('helvetica', 'normal');
            doc.text(f[1], x + 35, y);
        });
        yPos += 35;
        
        // ML Predictions
        doc.setTextColor(...green);
        doc.setFontSize(14);
        doc.setFont('helvetica', 'bold');
        doc.text('ML Predictions', margin, yPos);
        yPos += 8;
        
        const ml = lastAnalysisData.mlPredictions || {};
        doc.setTextColor(...dark);
        doc.setFontSize(10);
        doc.text('Water Requirement: ' + (ml.water_requirement_mm ? String(ml.water_requirement_mm) + ' mm' : String(ml.water_requirement || 'N/A')), margin, yPos);
        yPos += 5;
        doc.text('Fertilizer Need: ' + String(ml.fertilizer_requirement || 'N/A') + (ml.fertilizer_requirement === 'LOW' || ml.fertilizer_requirement === 'MEDIUM' || ml.fertilizer_requirement === 'HIGH' ? '' : ' kg/ha'), margin, yPos);
        yPos += 5;
        doc.text('Crop Stress Level: ' + String(ml.crop_stress || 'N/A'), margin, yPos);
        yPos += 12;
        
        // Current Situation
        const llm = lastAnalysisData.llmExplanation || {};
        if (llm.happening) {
            doc.setTextColor(...green);
            doc.setFontSize(14);
            doc.setFont('helvetica', 'bold');
            doc.text('Current Situation', margin, yPos);
            yPos += 8;
            
            doc.setTextColor(...dark);
            doc.setFontSize(10);
            doc.setFont('helvetica', 'normal');
            const happeningLines = doc.splitTextToSize(sanitizeText(llm.happening), pageWidth - 2*margin);
            doc.text(happeningLines, margin, yPos);
            yPos += happeningLines.length * 4.5 + 8;
        }
        
        // Check page
        if (yPos > pageHeight - 60) {
            doc.addPage();
            yPos = margin;
        }
        
        // Recommended Actions
        if (llm.actions) {
            doc.setTextColor(...green);
            doc.setFontSize(14);
            doc.setFont('helvetica', 'bold');
            doc.text('Recommended Actions', margin, yPos);
            yPos += 8;
            
            doc.setTextColor(...dark);
            doc.setFontSize(10);
            doc.setFont('helvetica', 'normal');
            const actionLines = doc.splitTextToSize(sanitizeText(llm.actions), pageWidth - 2*margin);
            doc.text(actionLines, margin, yPos);
            yPos += actionLines.length * 4.5 + 8;
        }
        
        // Weather
        const weather = lastAnalysisData.weather;
        if (weather && weather.current) {
            if (yPos > pageHeight - 60) {
                doc.addPage();
                yPos = margin;
            }
            
            doc.setTextColor(...green);
            doc.setFontSize(14);
            doc.setFont('helvetica', 'bold');
            doc.text('Weather Report', margin, yPos);
            yPos += 8;
            
            doc.setTextColor(...dark);
            doc.setFontSize(10);
            doc.text('Condition: ' + sanitizeText(weather.current.condition), margin, yPos);
            yPos += 5;
            doc.text('Temperature: ' + String(weather.current.temperature || 'N/A') + 'C', margin, yPos);
            yPos += 5;
            doc.text('Humidity: ' + String(weather.current.humidity || 'N/A') + '%', margin, yPos);
            yPos += 5;
            doc.text('Wind: ' + String(weather.current.wind || 'N/A') + ' km/h', margin, yPos);
            yPos += 10;
            
            // Forecast
            if (weather.forecast && weather.forecast.length > 0) {
                doc.setFont('helvetica', 'bold');
                doc.text('4-Day Forecast:', margin, yPos);
                yPos += 5;
                doc.setFont('helvetica', 'normal');
                weather.forecast.slice(0, 4).forEach(day => {
                    const dayText = (day.day || 'Day') + ': ' + String(day.temperature || day.temp || 'N/A') + 'C - ' + sanitizeText(day.condition);
                    doc.text(dayText, margin, yPos);
                    yPos += 5;
                });
                yPos += 5;
            }
        }
        
        // Deep Analysis
        if (llm.deep_analysis) {
            if (yPos > pageHeight - 60) {
                doc.addPage();
                yPos = margin;
            }
            
            doc.setTextColor(...green);
            doc.setFontSize(14);
            doc.setFont('helvetica', 'bold');
            doc.text('Scientific Analysis', margin, yPos);
            yPos += 8;
            
            doc.setTextColor(...dark);
            doc.setFontSize(10);
            doc.setFont('helvetica', 'normal');
            const deepLines = doc.splitTextToSize(sanitizeText(llm.deep_analysis), pageWidth - 2*margin);
            deepLines.forEach(line => {
                if (yPos > pageHeight - 15) {
                    doc.addPage();
                    yPos = margin;
                }
                doc.text(line, margin, yPos);
                yPos += 4.5;
            });
        }
        
        // Footer on all pages
        const totalPages = doc.internal.getNumberOfPages();
        for (let i = 1; i <= totalPages; i++) {
            doc.setPage(i);
            doc.setFontSize(8);
            doc.setTextColor(...muted);
            doc.text('CropFlow Report - Page ' + i + ' of ' + totalPages + ' | ' + dateStr, pageWidth/2, pageHeight - 8, { align: 'center' });
        }
        
        doc.save('CropFlow_Report_' + dateStr.replace(/\s/g, '_') + '.pdf');
        console.log('[PDF] Report generated successfully');
        
    } catch (error) {
        console.error('[PDF] Error:', error);
        alert('Error generating PDF: ' + error.message);
    } finally {
        btn.innerHTML = originalContent;
        btn.classList.remove('generating');
    }
}

// =============================================================================
// DOCX EXPORT FUNCTION (Supports Native Languages)
// =============================================================================

async function generateDOCXReport() {
    if (!lastAnalysisData) {
        alert('No analysis data available. Please run an analysis first.');
        return;
    }
    
    const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, BorderStyle, AlignmentType } = docx;
    
    const btn = document.querySelector('.docx-export-btn');
    const originalContent = btn.innerHTML;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Generating...';
    btn.classList.add('generating');
    
    try {
        const input = lastAnalysisData.userInput || {};
        const ml = lastAnalysisData.mlPredictions || {};
        const llm = lastAnalysisData.llmExplanation || {};
        const weather = lastAnalysisData.weather || {};
        
        const now = new Date();
        const dateStr = now.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' });
        const timeStr = now.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' });
        
        // Clean text function (keeps Unicode but removes markdown)
        const cleanText = (text) => {
            if (!text) return 'N/A';
            return String(text).replace(/\*\*/g, '').replace(/\*/g, '').trim() || 'N/A';
        };
        
        // Create document sections
        const children = [];
        
        // Header
        children.push(
            new Paragraph({
                children: [new TextRun({ text: ' CropFlow', bold: true, size: 48, color: '2E7D32' })],
                heading: HeadingLevel.TITLE
            }),
            new Paragraph({
                children: [new TextRun({ text: 'Smart Farming Companion', size: 24, color: '666666' })]
            }),
            new Paragraph({
                children: [new TextRun({ text: 'Report Generated: ' + dateStr + ' at ' + timeStr, size: 20, color: '888888' })],
                alignment: AlignmentType.RIGHT
            }),
            new Paragraph({ text: '' })
        );
        
        // Farm Analysis Report Title
        children.push(
            new Paragraph({
                children: [new TextRun({ text: 'Farm Analysis Report', bold: true, size: 36, color: '1B5E20' })],
                heading: HeadingLevel.HEADING_1,
                spacing: { after: 200 }
            })
        );
        
        // Farm Details Section
        children.push(
            new Paragraph({
                children: [new TextRun({ text: ' Farm Details (User Input)', bold: true, size: 28, color: '2E7D32' })],
                heading: HeadingLevel.HEADING_2,
                spacing: { before: 300, after: 100 }
            })
        );
        
        const farmDetails = [
            ['Crop Type', String(input.crop_type || 'N/A')],
            ['Season', String(input.season || 'N/A')],
            ['Growth Stage', String(input.growth_stage || 'N/A')],
            ['State', String(input.state || 'N/A')],
            ['Soil Type', String(input.soil_type || 'N/A')],
            ['Irrigation', String(input.irrigation_type || 'N/A')],
            ['Soil Moisture', String(input.soil_moisture_pct || 'N/A') + '%'],
            ['Air Temperature', String(input.air_temperature_c || 'N/A') + 'C'],
            ['Humidity', String(input.humidity_pct || 'N/A') + '%'],
            ['Soil pH', String(input.soil_ph || 'N/A')],
            ['Rainfall', String(input.rainfall_mm || 'N/A') + ' mm']
        ];
        
        farmDetails.forEach(([label, value]) => {
            children.push(new Paragraph({
                children: [
                    new TextRun({ text: label + ': ', bold: true, size: 22 }),
                    new TextRun({ text: value, size: 22 })
                ],
                spacing: { after: 50 }
            }));
        });
        
        // ML Predictions
        children.push(
            new Paragraph({
                children: [new TextRun({ text: ' ML Predictions', bold: true, size: 28, color: '2E7D32' })],
                heading: HeadingLevel.HEADING_2,
                spacing: { before: 300, after: 100 }
            }),
            new Paragraph({ children: [new TextRun({ text: 'Water Requirement: ', bold: true }), new TextRun({ text: ml.water_requirement_mm ? String(ml.water_requirement_mm) + ' mm' : String(ml.water_requirement || 'N/A') })] }),
            new Paragraph({ children: [new TextRun({ text: 'Fertilizer Need: ', bold: true }), new TextRun({ text: String(ml.fertilizer_requirement || 'N/A') + (ml.fertilizer_requirement === 'LOW' || ml.fertilizer_requirement === 'MEDIUM' || ml.fertilizer_requirement === 'HIGH' ? '' : ' kg/ha') })] }),
            new Paragraph({ children: [new TextRun({ text: 'Crop Stress Level: ', bold: true }), new TextRun({ text: String(ml.crop_stress || 'N/A') })] })
        );
        
        // Current Situation (Native Language Supported!)
        if (llm.happening) {
            children.push(
                new Paragraph({
                    children: [new TextRun({ text: ' Current Situation', bold: true, size: 28, color: '2E7D32' })],
                    heading: HeadingLevel.HEADING_2,
                    spacing: { before: 300, after: 100 }
                }),
                new Paragraph({ children: [new TextRun({ text: cleanText(llm.happening), size: 22 })] })
            );
        }
        
        // Recommended Actions
        if (llm.actions) {
            children.push(
                new Paragraph({
                    children: [new TextRun({ text: ' Recommended Actions', bold: true, size: 28, color: '2E7D32' })],
                    heading: HeadingLevel.HEADING_2,
                    spacing: { before: 300, after: 100 }
                }),
                new Paragraph({ children: [new TextRun({ text: cleanText(llm.actions), size: 22 })] })
            );
        }
        
        // Weather Report
        if (weather.current) {
            children.push(
                new Paragraph({
                    children: [new TextRun({ text: ' Weather Report', bold: true, size: 28, color: '2E7D32' })],
                    heading: HeadingLevel.HEADING_2,
                    spacing: { before: 300, after: 100 }
                }),
                new Paragraph({ children: [new TextRun({ text: 'Condition: ' + cleanText(weather.current.condition) })] }),
                new Paragraph({ children: [new TextRun({ text: 'Temperature: ' + String(weather.current.temperature || 'N/A') + 'C' })] }),
                new Paragraph({ children: [new TextRun({ text: 'Humidity: ' + String(weather.current.humidity || 'N/A') + '%' })] }),
                new Paragraph({ children: [new TextRun({ text: 'Wind: ' + String(weather.current.wind || 'N/A') + ' km/h' })] })
            );
            
            // 4-Day Forecast
            if (weather.forecast && weather.forecast.length > 0) {
                children.push(
                    new Paragraph({
                        children: [new TextRun({ text: '4-Day Forecast:', bold: true, size: 22 })],
                        spacing: { before: 200, after: 100 }
                    })
                );
                
                weather.forecast.slice(0, 4).forEach(day => {
                    children.push(new Paragraph({
                        children: [new TextRun({ text: (day.day || 'Day') + ': ' + String(day.temperature || day.temp || 'N/A') + 'C - ' + cleanText(day.condition) })]
                    }));
                });
            }
        }
        
        // Scientific Analysis
        if (llm.deep_analysis) {
            children.push(
                new Paragraph({
                    children: [new TextRun({ text: ' Scientific Analysis', bold: true, size: 28, color: '2E7D32' })],
                    heading: HeadingLevel.HEADING_2,
                    spacing: { before: 300, after: 100 }
                }),
                new Paragraph({ children: [new TextRun({ text: cleanText(llm.deep_analysis), size: 22 })] })
            );
        }
        
        // Footer
        children.push(
            new Paragraph({ text: '', spacing: { before: 500 } }),
            new Paragraph({
                children: [new TextRun({ text: '--- CropFlow Report | ' + dateStr + ' ---', size: 18, color: '888888' })],
                alignment: AlignmentType.CENTER
            })
        );
        
        // Create document
        const doc = new Document({
            sections: [{
                properties: {},
                children: children
            }]
        });
        
        // Generate and download
        const blob = await Packer.toBlob(doc);
        saveAs(blob, 'CropFlow_Report_' + dateStr.replace(/\s/g, '_') + '.docx');
        
        console.log('[DOCX] Report generated successfully with native language support');
        
    } catch (error) {
        console.error('[DOCX] Error:', error);
        alert('Error generating DOCX: ' + error.message);
    } finally {
        btn.innerHTML = originalContent;
        btn.classList.remove('generating');
    }
}





// =============================================================================
// VOICE FEATURES - Speech-to-Text & Text-to-Speech
// =============================================================================

const voiceLanguageMap = {
    'en': 'en-IN', 'hi': 'hi-IN', 'te': 'te-IN', 'ta': 'ta-IN',
    'kn': 'kn-IN', 'ml': 'ml-IN', 'mr': 'mr-IN', 'bn': 'bn-IN',
    'gu': 'gu-IN', 'pa': 'pa-IN', 'or': 'or-IN'
};

let recognition = null;
let isListening = false;

function initSpeechRecognition() {
    if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
        console.warn('[Voice] Not supported');
        return false;
    }
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    recognition = new SpeechRecognition();
    const langCode = typeof getCurrentLanguageCode === 'function' ? getCurrentLanguageCode() : 'en';
    recognition.lang = voiceLanguageMap[langCode] || 'en-IN';
    recognition.continuous = false;
    recognition.interimResults = true;
    
    recognition.onstart = () => { isListening = true; updateMicButton(true); };
    recognition.onresult = (event) => {
        let text = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
            text = event.results[i][0].transcript;
        }
        document.getElementById('farmiInput').value = text;
    };
    recognition.onerror = (e) => { isListening = false; updateMicButton(false); };
    recognition.onend = () => {
        isListening = false;
        updateMicButton(false);
        const input = document.getElementById('farmiInput');
        if (input.value.trim()) sendFarmiMessage();
    };
    return true;
}

function toggleVoiceInput() {
    if (!recognition && !initSpeechRecognition()) {
        alert('Voice not supported. Use Chrome/Edge.');
        return;
    }
    const langCode = typeof getCurrentLanguageCode === 'function' ? getCurrentLanguageCode() : 'en';
    recognition.lang = voiceLanguageMap[langCode] || 'en-IN';
    if (isListening) recognition.stop();
    else try { recognition.start(); } catch(e) { recognition.stop(); setTimeout(() => recognition.start(), 100); }
}

function updateMicButton(listening) {
    const btn = document.getElementById('farmiVoiceBtn');
    const icon = document.getElementById('farmiMicIcon');
    if (!btn || !icon) return;
    btn.classList.toggle('listening', listening);
    icon.className = listening ? 'fa-solid fa-stop' : 'fa-solid fa-microphone';
    btn.title = listening ? 'Stop' : 'Speak';
}

function speakText(text, btn) {
    if (!('speechSynthesis' in window)) return;
    speechSynthesis.cancel();
    const clean = text.replace(/[^\u0000-\u007F\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0B00-\u0B7F\u0C00-\u0C7F\u0D00-\u0D7F\u0B80-\u0BFF\u0A80-\u0AFF\s.,!?]/g, '').replace(/\s+/g, ' ').trim();
    if (!clean) return;
    const utter = new SpeechSynthesisUtterance(clean);
    const lang = typeof getCurrentLanguageCode === 'function' ? getCurrentLanguageCode() : 'en';
    utter.lang = voiceLanguageMap[lang] || 'en-IN';
    utter.rate = 0.9;
    if (btn) {
        utter.onstart = () => { btn.classList.add('speaking'); btn.querySelector('i').className = 'fa-solid fa-stop'; };
        utter.onend = () => { btn.classList.remove('speaking'); btn.querySelector('i').className = 'fa-solid fa-volume-up'; };
    }
    speechSynthesis.speak(utter);
}

function toggleSpeak(btn, text) {
    if (btn.classList.contains('speaking')) {
        speechSynthesis.cancel();
        btn.classList.remove('speaking');
        btn.querySelector('i').className = 'fa-solid fa-volume-up';
    } else {
        speechSynthesis.cancel();
        speakText(text, btn);
    }
}

(function() {
    const orig = window.addFarmiMessage;
    window.addFarmiMessage = function(text, type) {
        const container = document.getElementById('farmiMessages');
        const div = document.createElement('div');
        div.className = 'farmi-message ' + type;
        const formatted = formatFarmiMessage(text);
        if (type === 'bot') {
            const safe = text.replace(/'/g, "\\'").replace(/\n/g, ' ');
            div.innerHTML = '<div class="message-avatar"></div><div class="message-content">' + formatted + '</div><button class="farmi-speak-btn" onclick="toggleSpeak(this,\'' + safe + '\')" title="Listen"><i class="fa-solid fa-volume-up"></i></button>';
        } else {
            div.innerHTML = '<div class="message-avatar"></div><div class="message-content"><p>' + text + '</p></div>';
        }
        container.appendChild(div);
        container.scrollTop = container.scrollHeight;
    };
})();

document.addEventListener('DOMContentLoaded', initSpeechRecognition);
