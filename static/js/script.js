(function () {
    const processForm = document.getElementById("processForm");
    const processBtn = document.getElementById("processBtn");
    const processingSpinner = document.getElementById("processingSpinner");
    const btnLabel = processBtn ? processBtn.querySelector(".btn-label") : null;

    if (processForm && processBtn && processingSpinner && btnLabel) {
        processForm.addEventListener("submit", (event) => {
            if (!processForm.checkValidity()) {
                event.preventDefault();
                processForm.reportValidity();
                return;
            }

            processBtn.disabled = true;
            processingSpinner.classList.remove("d-none");
            btnLabel.textContent = "Processing...";

            // Fallback in case navigation does not occur (network/server issue).
            window.setTimeout(() => {
                if (document.visibilityState === "visible") {
                    processBtn.disabled = false;
                    processingSpinner.classList.add("d-none");
                    btnLabel.textContent = "Process";
                }
            }, 15000);
        });
    }

    const compareSlider = document.getElementById("compareSlider");
    const originalPane = document.getElementById("originalPane");
    const restoredPane = document.getElementById("restoredPane");

    if (compareSlider && originalPane && restoredPane) {
        const setCompareValue = (value) => {
            const clamped = Math.max(10, Math.min(90, Number(value) || 50));
            compareSlider.value = String(clamped);
            originalPane.style.width = `${clamped}%`;
            restoredPane.style.width = `${100 - clamped}%`;
        };

        compareSlider.addEventListener("input", (event) => {
            setCompareValue(event.target.value);
        });

        setCompareValue(compareSlider.value);
    }

})();
