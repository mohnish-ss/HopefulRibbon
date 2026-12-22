(() => {
  const diagnosisForm = document.getElementById('diagnosis-form');
  const locationButton = document.getElementById('use-location');
  const locationStatus = document.getElementById('location-status');

  // Every dynamic value is inserted with textContent, never as markup.
  function el(tag, className, text, children = []) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    children.forEach((child) => node.appendChild(child));
    return node;
  }

  function showError(message) {
    let errorMessage = document.getElementById('form-error');
    if (!errorMessage) {
      errorMessage = el('p', 'form-error');
      errorMessage.id = 'form-error';
      errorMessage.setAttribute('role', 'alert');
      diagnosisForm.appendChild(errorMessage);
    }
    errorMessage.textContent = message;
  }

  function clearError() {
    const errorMessage = document.getElementById('form-error');
    if (errorMessage) errorMessage.remove();
  }

  function renderResult(data, name) {
    const isMalignant = data.prediction === 'Malignant';
    let resultCard = document.getElementById('result-card');
    if (!resultCard) {
      resultCard = document.createElement('div');
      resultCard.id = 'result-card';
      diagnosisForm.parentElement.appendChild(resultCard);
    }
    resultCard.className = `result-card ${isMalignant ? 'malignant' : 'benign'}`;
    resultCard.setAttribute('role', 'status');

    const icon = el('div', 'result-icon', isMalignant ? '⚠️' : '✅');
    icon.setAttribute('aria-hidden', 'true');

    const children = [
      icon,
      el('p', 'result-name', 'Analysis for ', [el('strong', '', name)]),
      el('h3', '', data.message),
      el('span', 'result-pill', isMalignant ? 'Malignant (M)' : 'Benign (B)'),
      el(
        'p',
        'result-probability',
        `Malignant-class probability: ${(data.malignant_probability * 100).toFixed(1)}%`
      ),
      el('p', 'result-disclaimer', data.disclaimer),
    ];

    if (data.facilities.length) {
      const items = data.facilities.map((facility) =>
        el('li', '', null, [
          el('strong', '', facility.name),
          document.createElement('br'),
          document.createTextNode(facility.address),
        ])
      );
      children.push(
        el('div', 'facility-list', null, [
          el('h4', '', 'Nearby medical facilities'),
          el('ul', '', null, items),
        ])
      );
    } else if (data.facility_message) {
      children.push(el('p', 'facility-message', data.facility_message));
    }

    resultCard.replaceChildren(...children);
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  locationButton.addEventListener('click', () => {
    if (!navigator.geolocation) {
      locationStatus.textContent =
        'Location is unavailable in this browser; the postal code will be used.';
      return;
    }
    locationStatus.textContent = 'Requesting location permission…';
    navigator.geolocation.getCurrentPosition(
      (position) => {
        document.getElementById('latitude').value = position.coords.latitude;
        document.getElementById('longitude').value = position.coords.longitude;
        locationStatus.textContent = 'Location added for nearby facility lookup.';
      },
      () => {
        locationStatus.textContent =
          'Location permission was unavailable; the postal code will be used.';
      },
      { enableHighAccuracy: false, timeout: 5000, maximumAge: 300000 }
    );
  });

  diagnosisForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    clearError();

    const submitButton = diagnosisForm.querySelector('.btn-submit');
    const originalLabel = submitButton.textContent;
    submitButton.disabled = true;
    submitButton.textContent = 'Analyzing…';

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        body: new FormData(diagnosisForm),
      });
      let data;
      try {
        data = await response.json();
      } catch (_parseError) {
        throw new Error('Unable to analyze the submitted data.');
      }
      if (!response.ok) throw new Error(data.error || 'Unable to analyze the submitted data.');

      const name = diagnosisForm.querySelector('[name="name"]').value || 'your sample';
      renderResult(data, name);
    } catch (error) {
      showError(error.message);
    } finally {
      submitButton.disabled = false;
      submitButton.textContent = originalLabel;
    }
  });
})();
