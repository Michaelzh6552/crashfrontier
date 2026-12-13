// Chromium blocks file:// workers. Only the offline build supplies the worker source.
if (location.protocol === "file:") {
  const NativeWorker = window.Worker;
  window.Worker = class extends NativeWorker {
    constructor(resource, options) {
      const url = new URL(resource, location.href);
      const embedded = document.getElementById("cf-offline-search-worker");
      if (/\/workers\/search\.[^/]+\.js$/.test(url.pathname) && embedded) {
        const source = JSON.parse(embedded.textContent);
        super(URL.createObjectURL(new Blob([source], { type: "text/javascript" })), options);
      } else {
        super(resource, options);
      }
    }
  };
}
