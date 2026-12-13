(() => {
  const bar = document.createElement("div");
  bar.className = "cf-reading-progress";
  bar.setAttribute("aria-hidden", "true");
  document.body.appendChild(bar);

  let frame = 0;
  function update() {
    frame = 0;
    const root = document.documentElement;
    const distance = root.scrollHeight - innerHeight;
    const value = distance > 0 ? Math.min(1, Math.max(0, root.scrollTop / distance)) : 0;
    bar.style.transform = `scaleX(${value})`;
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(update);
  }

  addEventListener("scroll", schedule, { passive: true });
  addEventListener("resize", schedule, { passive: true });
  addEventListener("pageshow", schedule);
  if ("ResizeObserver" in window) new ResizeObserver(schedule).observe(document.body);
  update();
})();
