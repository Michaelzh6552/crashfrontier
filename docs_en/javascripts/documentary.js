(() => {
  const motion = window.matchMedia("(prefers-reduced-motion: no-preference)");
  const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)");

  function addArtPointer(hero, art) {
    const svg = art.querySelector("svg");
    let frame = 0;
    const reset = () => {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      svg.style.removeProperty("--doc-art-x");
      svg.style.removeProperty("--doc-art-y");
    };
    hero.addEventListener("pointermove", (event) => {
      if (!motion.matches || !finePointer.matches) return;
      const rect = hero.getBoundingClientRect();
      const x = ((event.clientX - rect.left) / rect.width - 0.5) * 7;
      const y = ((event.clientY - rect.top) / rect.height - 0.5) * 5;
      if (frame) cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        svg.style.setProperty("--doc-art-x", `${x.toFixed(2)}px`);
        svg.style.setProperty("--doc-art-y", `${y.toFixed(2)}px`);
        frame = 0;
      });
    }, { passive: true });
    hero.addEventListener("pointerleave", reset);
    hero.addEventListener("blur", reset, true);
    motion.addEventListener("change", reset);
  }

  function enhanceCode(body) {
    const labels = {
      python: "PYTHON", bash: "SHELL", sh: "SHELL", text: "OUTPUT",
      bibtex: "BIBTEX", json: "JSON", yaml: "YAML", csv: "CSV",
    };
    body.querySelectorAll(".highlight").forEach((block) => {
      const match = block.className.match(/language-([\w+-]+)/);
      const language = match ? match[1].toLowerCase() : "text";
      block.dataset.cfCode = labels[language] || language.toUpperCase();
    });
  }

  function enhanceFigures(body) {
    const figures = Array.from(body.querySelectorAll("figure.cf-example-figure"));
    figures.forEach((figure, index) => {
      figure.dataset.cfPlate = `Figure ${String(index + 1).padStart(2, "0")}`;
    });
    if (!figures.length || !window.HTMLDialogElement?.prototype.showModal) return;

    const dialog = document.createElement("dialog");
    dialog.className = "cf-plate-dialog";
    dialog.setAttribute("aria-label", "Expanded figure");
    dialog.innerHTML = `
      <div class="cf-plate-dialog__bar">
        <span>Crash Frontier</span>
        <button class="cf-plate-dialog__close" type="button" aria-label="Close expanded figure">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
            <path d="M5 5l14 14M19 5L5 19" />
          </svg>
        </button>
      </div>
      <figure>
        <div class="cf-plate-dialog__canvas" tabindex="0" role="region" aria-label="Enlarged figure. Scroll horizontally on small screens."><img alt=""></div>
        <figcaption></figcaption>
      </figure>`;
    document.body.appendChild(dialog);
    const dialogImage = dialog.querySelector("img");
    const dialogCaption = dialog.querySelector("figcaption");
    const closeButton = dialog.querySelector("button");
    const updateWidth = () => {
      const ratio = dialogImage.naturalWidth / Math.max(1, dialogImage.naturalHeight);
      dialog.classList.toggle("cf-plate-dialog--wide", ratio > 1.8);
    };
    dialogImage.addEventListener("load", updateWidth);
    let trigger = null;
    let previousOverflow = "";

    const close = () => dialog.close();
    closeButton.addEventListener("click", close);
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) close();
    });
    dialog.addEventListener("close", () => {
      document.documentElement.style.overflow = previousOverflow;
      trigger?.focus({ preventScroll: true });
    });

    figures.forEach((figure, index) => {
      const image = figure.querySelector("img");
      if (!image) return;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "cf-plate-open";
      button.setAttribute("aria-label", `Expand figure ${index + 1}: ${image.alt}`);
      button.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">
          <path d="M8 3H3v5M16 3h5v5M8 21H3v-5M16 21h5v-5" />
        </svg><span>Enlarge</span>`;
      figure.insertBefore(button, image);
      image.style.cursor = "zoom-in";
      image.addEventListener("click", () => button.click());
      button.addEventListener("click", () => {
        trigger = button;
        dialogImage.src = image.currentSrc || image.src;
        dialogImage.alt = image.alt;
        if (dialogImage.complete) updateWidth();
        dialogCaption.textContent = figure.querySelector("figcaption")?.textContent.trim() || image.alt;
        previousOverflow = document.documentElement.style.overflow;
        document.documentElement.style.overflow = "hidden";
        dialog.showModal();
        dialog.querySelector(".cf-plate-dialog__canvas").scrollLeft = 0;
        closeButton.focus({ preventScroll: true });
      });
    });
  }

  const body = document.querySelector(".cf-doc-body");
  if (body) {
    enhanceCode(body);
    enhanceFigures(body);
    const art = document.querySelector(".cf-doc-art");
    if (art) addArtPointer(art.closest(".cf-doc-hero"), art);
  }
})();
