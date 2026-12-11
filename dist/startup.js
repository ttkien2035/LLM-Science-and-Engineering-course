'use strict';

// Deferred course scripts must all belong to the same release before app.js runs.
(() => {
  const url = new URL(location.href);
  const retried = url.searchParams.has('lmse_retry');
  const panel = document.getElementById('startup');
  const clearRetry = () => {
    if (!retried) return;
    url.searchParams.delete('lmse_retry');
    history.replaceState(history.state, '', url);
  };

  function recover() {
    if (!retried) {
      panel.querySelector('h1').textContent = 'Retrying the course download…';
      url.searchParams.set('lmse_retry', '1');
      setTimeout(() => location.replace(url), 1000);
      return;
    }
    clearRetry();
    panel.querySelector('h1').textContent = 'The course could not load';
    panel.querySelector('p').textContent = 'Some course files are unavailable. Please try again in a moment.';
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.textContent = 'Try again';
    retry.addEventListener('click', () => location.reload());
    panel.append(retry);
  }

  const ready = typeof SESSIONS !== 'undefined' && typeof WEEKS !== 'undefined'
    && typeof PAPERS !== 'undefined' && typeof FRONTIER_DOSSIERS !== 'undefined'
    && typeof learningPath === 'function'
    && typeof SESSION_DEEP !== 'undefined' && typeof DEEP_RESOURCES !== 'undefined'
    && typeof COURSE_UNITS !== 'undefined' && typeof QUALIFYING_GATES !== 'undefined'
    && typeof SESSION_PACING !== 'undefined' && typeof NOTATION_ROSETTA !== 'undefined'
    && SESSIONS.every(session => SESSION_DEEP[session.id] && COURSE_UNITS[session.id] && SESSION_PACING[session.id])
    && WEEKS.every(week => week.sessions.every(id => SESSIONS.some(s => s.id === id)));
  if (!ready) return recover();

  const app = document.createElement('script');
  app.src = new URL('app.js' + new URL(document.currentScript.src).search, document.baseURI).href;
  app.onerror = recover;
  // A server can return an HTML fallback with HTTP 200, which also fires load.
  app.onload = () => panel.isConnected ? recover() : clearRetry();
  document.head.append(app);
})();
