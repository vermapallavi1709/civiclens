// Saved reports, kept on this phone only (IndexedDB), with a smaller copy of each photo.
"use strict";

const Store = (() => {
  let db = null;

  function open() {
    if (db) return Promise.resolve(db);
    return new Promise((resolve, reject) => {
      const r = indexedDB.open("civiclens", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("reports", { keyPath: "id", autoIncrement: true });
      r.onsuccess = () => resolve((db = r.result));
      r.onerror = () => reject(r.error);
    });
  }

  async function run(mode, action) {
    const tx = (await open()).transaction("reports", mode);
    const req = action(tx.objectStore("reports"));
    return new Promise((resolve, reject) => {
      tx.oncomplete = () => resolve(req.result);
      tx.onabort = tx.onerror = () => reject(tx.error || req.error);
    });
  }

  return {
    add: (report) => run("readwrite", (s) => s.add(report)),
    put: (report) => run("readwrite", (s) => s.put(report)),
    get: (id) => run("readonly", (s) => s.get(id)),
    remove: (id) => run("readwrite", (s) => s.delete(id)),
    all: async () => (await run("readonly", (s) => s.getAll())).reverse(),
  };
})();
