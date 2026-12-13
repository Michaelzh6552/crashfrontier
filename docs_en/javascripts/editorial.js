(() => {
  const motion = window.matchMedia("(prefers-reduced-motion: no-preference)");
  const pointer = window.matchMedia("(hover: hover) and (pointer: fine)");
  const desktop = window.matchMedia("(min-width: 1101px)");
  const hero = document.querySelector(".cf-ed-hero");
  const stage = document.querySelector(".cf-ed-plate__stage");
  let plateFrame = 0;

  function resetPlate() {
    if (plateFrame) cancelAnimationFrame(plateFrame);
    plateFrame = 0;
    if (!stage) return;
    stage.classList.remove("is-tracking");
    stage.style.removeProperty("--plate-x");
    stage.style.removeProperty("--plate-y");
  }

  function trackPlate(event) {
    if (!stage || !hero || !motion.matches || !pointer.matches || !desktop.matches) return;
    const rect = hero.getBoundingClientRect();
    const x = Math.max(-1, Math.min(1, ((event.clientX - rect.left) / rect.width - 0.5) * 2));
    const y = Math.max(-1, Math.min(1, ((event.clientY - rect.top) / rect.height - 0.5) * 2));
    if (plateFrame) cancelAnimationFrame(plateFrame);
    plateFrame = requestAnimationFrame(() => {
      stage.style.setProperty("--plate-x", `${(-y * 1.6).toFixed(2)}deg`);
      stage.style.setProperty("--plate-y", `${(x * 2.2).toFixed(2)}deg`);
      stage.classList.add("is-tracking");
      plateFrame = 0;
    });
  }

  if (hero && stage) {
    hero.addEventListener("pointermove", trackPlate, { passive: true });
    hero.addEventListener("pointerleave", resetPlate);
    motion.addEventListener("change", resetPlate);
    pointer.addEventListener("change", resetPlate);
    desktop.addEventListener("change", resetPlate);
  }

  const replay = document.querySelector(".cf-ed-replay");
  const concept = document.querySelector(".cf-ed-concept");
  replay?.addEventListener("click", () => {
    const animations = concept?.getAnimations({ subtree: true }) ?? [];
    animations.forEach((animation) => {
      animation.cancel();
      animation.play();
    });
  });

  document.querySelectorAll("[data-magnetic]").forEach((element) => {
    let frame = 0;
    const reset = () => {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      element.style.removeProperty("--mag-x");
      element.style.removeProperty("--mag-y");
    };
    element.addEventListener("pointermove", (event) => {
      if (!motion.matches || !pointer.matches) return;
      const rect = element.getBoundingClientRect();
      const x = Math.max(-4, Math.min(4, (event.clientX - rect.left - rect.width / 2) * 0.055));
      const y = Math.max(-3, Math.min(3, (event.clientY - rect.top - rect.height / 2) * 0.08));
      if (frame) cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        element.style.setProperty("--mag-x", `${x.toFixed(2)}px`);
        element.style.setProperty("--mag-y", `${y.toFixed(2)}px`);
        frame = 0;
      });
    }, { passive: true });
    element.addEventListener("pointerleave", reset);
    element.addEventListener("blur", reset);
  });

  const atlas = document.querySelector(".cf-ed-atlas");
  if (atlas) {
    let frame = 0;
    let artX = 0;
    let artRotation = 0;
    let driftLayers = null;

    function renderAtlas() {
      frame = 0;
      if (!motion.matches) return;
      const rect = atlas.getBoundingClientRect();
      const progress = Math.max(0, Math.min(1, (innerHeight - rect.top) / (innerHeight + rect.height)));
      const spread = (progress - 0.5) * 64;
      atlas.style.setProperty("--atlas-y", `${((0.5 - progress) * 64).toFixed(2)}px`);
      atlas.style.setProperty("--atlas-x", `${artX.toFixed(2)}px`);
      atlas.style.setProperty("--atlas-scale", (1.045 - progress * 0.04).toFixed(4));
      atlas.style.setProperty("--atlas-rotation", `${artRotation.toFixed(3)}deg`);
      const motionTarget = driftLayers || atlas;
      motionTarget.style.setProperty("--pair-y", `${(-spread).toFixed(2)}px`);
      motionTarget.style.setProperty("--eight-y", `${(spread * 0.35).toFixed(2)}px`);
      motionTarget.style.setProperty("--wing-y", `${spread.toFixed(2)}px`);
    }

    function queueAtlas() {
      if (!frame && motion.matches && !document.hidden) frame = requestAnimationFrame(renderAtlas);
    }

    function resetAtlas() {
      artX = 0;
      artRotation = 0;
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      ["--atlas-y", "--atlas-x", "--atlas-scale", "--atlas-rotation", "--pair-y", "--eight-y", "--wing-y"]
        .forEach((property) => {
          atlas.style.removeProperty(property);
          driftLayers?.style.removeProperty(property);
        });
      queueAtlas();
    }

    atlas.addEventListener("pointermove", (event) => {
      if (!pointer.matches || !desktop.matches || !motion.matches) return;
      const rect = atlas.getBoundingClientRect();
      const position = (event.clientX - rect.left) / rect.width - 0.5;
      artX = position * 16;
      artRotation = position * 1.6;
      queueAtlas();
    }, { passive: true });
    atlas.addEventListener("pointerleave", resetAtlas);
    window.addEventListener("scroll", queueAtlas, { passive: true });
    window.addEventListener("resize", queueAtlas, { passive: true });
    document.addEventListener("visibilitychange", queueAtlas);
    motion.addEventListener("change", resetAtlas);

    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver((entries) => {
        atlas.classList.toggle("is-near", entries[0].isIntersecting);
        if (entries[0].isIntersecting) queueAtlas();
      }, { rootMargin: "12% 0px", threshold: 0.01 });
      observer.observe(atlas);
    } else {
      atlas.classList.add("is-near");
    }

    async function animateSculpture() {
      const image = atlas.querySelector("[data-sculpture]");
      if (!image) return;
      const embeddedSource = document.getElementById("cf-frontier-sculpture-source");
      let markup;
      if (embeddedSource) {
        markup = JSON.parse(embeddedSource.textContent);
      } else {
        const response = await fetch(image.currentSrc || image.src, { credentials: "same-origin" });
        if (!response.ok) return;
        markup = await response.text();
      }
      const documentXML = new DOMParser().parseFromString(markup, "image/svg+xml");
      const svg = documentXML.documentElement;
      if (svg.tagName.toLowerCase() !== "svg" || documentXML.querySelector("parsererror")) return;

      // Composite the layers without repainting the SVG mesh on each frame.
      const layers = document.createElement("div");
      layers.className = "cf-ed-atlas__sculpture cf-ed-atlas__layers";
      layers.setAttribute("aria-hidden", "true");
      const pending = [];
      const bounds = svg.viewBox.baseVal;
      let wingGroup = null;
      for (const name of ["base", "pair", "eight", "wing"]) {
        const url = new URL(image.currentSrc || image.src);
        url.pathname = url.pathname.replace(/\.svg$/i, `-${name}.png`);
        const layer = document.createElement("img");
        layer.className = `cf-ed-atlas__layer cf-ed-atlas__layer--${name}`;
        layer.alt = "";
        layer.width = bounds.width;
        layer.height = bounds.height;
        layer.decoding = "async";
        layer.setAttribute("aria-hidden", "true");
        const loaded = new Promise((resolve, reject) => {
          layer.addEventListener("load", resolve, { once: true });
          layer.addEventListener("error", () => reject(new Error(`Unable to load ${url.pathname}`)), { once: true });
        });
        layer.src = url.href;
        const drift = document.createElement("div");
        drift.className = `cf-ed-atlas__drift sculpture-${name === "base" ? "orbits" : name}`;
        if (name === "wing") {
          wingGroup = drift;
          wingGroup.classList.add("cf-ed-atlas__wing-group");
        }
        drift.appendChild(layer);
        layers.appendChild(drift);
        pending.push(loaded);
      }

      await Promise.all(pending);
      driftLayers = layers;
      image.replaceWith(layers);

      const anchor = Array.from(svg.children).find((element) =>
        element.tagName.toLowerCase() === "circle" && !element.hasAttribute("fill"));
      if (wingGroup && anchor && bounds.width && bounds.height) {
        const signal = document.createElement("span");
        signal.className = "cf-ed-atlas__signal";
        signal.setAttribute("aria-hidden", "true");
        wingGroup.appendChild(signal);
        const positionSignal = () => {
          const width = wingGroup.clientWidth;
          const height = wingGroup.clientHeight;
          const scale = Math.min(width / bounds.width, height / bounds.height);
          signal.style.left = `${(width - bounds.width * scale) / 2 + (Number(anchor.getAttribute("cx")) - bounds.x) * scale}px`;
          signal.style.top = `${(height - bounds.height * scale) / 2 + (Number(anchor.getAttribute("cy")) - bounds.y) * scale}px`;
          signal.style.width = `${2 * Number(anchor.getAttribute("r")) * scale}px`;
        };
        if ("ResizeObserver" in window) new ResizeObserver(positionSignal).observe(wingGroup);
        window.addEventListener("resize", positionSignal, { passive: true });
        positionSignal();
      }

      atlas.classList.add("cf-atlas--live");
      queueAtlas();
    }

    // Keep the static SVG if any layer fails to load.
    animateSculpture().catch(() => {});
    queueAtlas();
  }
})();
