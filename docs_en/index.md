<div class="cf-ed">

<section class="cf-ed-hero">
  <img class="cf-ed-field" src="assets/images/hero/frontier-field.svg" alt="" aria-hidden="true">
  <div class="cf-ed-hero__glow" aria-hidden="true"></div>
  <span class="cf-ed-hero__side" aria-hidden="true">Probability · Depth · Constraint</span>
  <div class="cf-ed-hero__inner">
    <div class="cf-ed-masthead">
      <span>Crash Frontier</span>
      <span>The geometry of the tail</span>
    </div>
    <div class="cf-ed-hero__grid">
      <div class="cf-ed-hero__copy">
        <p class="cf-ed-overline"><span></span>Option-implied crash bounds</p>
        <h1>
          <span class="cf-ed-title-line l1"><span>How likely?</span></span>
          <span class="cf-ed-title-line l2"><span><em>How deep?</em></span></span>
        </h1>
        <p class="cf-ed-lead">
          <strong>Crash Frontier</strong> calculates the range of losses and
          conditional depths consistent with option bid and ask prices
          at each possible crash probability.
        </p>
        <div class="cf-ed-actions">
          <a class="cf-ed-btn cf-ed-btn--primary" href="getting-started/first-frontier.html" data-magnetic><span class="cf-ed-btn__label">Run the first example</span><svg class="cf-ed-btn__icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>
          <a class="cf-ed-btn cf-ed-btn--ghost" href="getting-started/data.html" data-magnetic><span class="cf-ed-btn__label">Load market data</span><svg class="cf-ed-btn__icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>
        </div>
        <dl class="cf-ed-facts">
          <div><dt>γ = 0</dt><dd>Risk-neutral LP</dd></div>
          <div><dt>γ = 1, 2</dt><dd>Physical SOCP</dd></div>
          <div><dt>Input</dt><dd>Option quotes</dd></div>
          <div><dt>Export</dt><dd>CSV · JSON · PNG · PDF</dd></div>
        </dl>
      </div>
      <figure class="cf-ed-plate">
        <span class="cf-ed-ghost" aria-hidden="true">γ</span>
        <div class="cf-ed-plate__stage">
          <div class="cf-ed-plate__frame">
            <div class="cf-ed-plate__meta" aria-hidden="true"><span>Admissible scenarios</span><span>p<sub>K</sub> × s<sub>K</sub></span></div>
            <svg class="cf-ed-concept" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 860" role="img" aria-labelledby="cf-hero-title cf-hero-desc">
              <title id="cf-hero-title">Crash frontier concept</title>
              <desc id="cf-hero-desc">Nested identified sets for crash probability and conditional depth — put pair, local eight, complete put wing — inside the region that separate marginal bounds allow.</desc>
              <defs>
                <linearGradient id="cfWingFill" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stop-color="#f3c464" stop-opacity="0.36"/>
                  <stop offset="1" stop-color="#d99f35" stop-opacity="0.10"/>
                </linearGradient>
                <linearGradient id="cfGoldStroke" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stop-color="#d99f35"/>
                  <stop offset="0.5" stop-color="#f5cd70"/>
                  <stop offset="1" stop-color="#d99f35"/>
                </linearGradient>
                <linearGradient id="cfPairFill" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stop-color="#7ea4dd" stop-opacity="0.17"/>
                  <stop offset="1" stop-color="#7ea4dd" stop-opacity="0.04"/>
                </linearGradient>
                <linearGradient id="cfEightFill" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0" stop-color="#8fb0e0" stop-opacity="0.24"/>
                  <stop offset="1" stop-color="#8fb0e0" stop-opacity="0.07"/>
                </linearGradient>
                <radialGradient id="cfScenarioGlow">
                  <stop offset="0" stop-color="#f3c464" stop-opacity="0.3"/>
                  <stop offset="1" stop-color="#f3c464" stop-opacity="0"/>
                </radialGradient>
                <filter id="cfWingGlow" x="-20%" y="-30%" width="140%" height="160%">
                  <feGaussianBlur stdDeviation="3" result="blur"/>
                  <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                </filter>
              </defs>
              <g stroke="#b6d0f0" stroke-opacity="0.09" stroke-width="1" stroke-dasharray="2 7">
                <line x1="290" y1="130" x2="290" y2="750"/>
                <line x1="470" y1="130" x2="470" y2="750"/>
                <line x1="650" y1="130" x2="650" y2="750"/>
                <line x1="830" y1="130" x2="830" y2="750"/>
                <line x1="1010" y1="130" x2="1010" y2="750"/>
                <line x1="100" y1="220" x2="1100" y2="220"/>
                <line x1="100" y1="350" x2="1100" y2="350"/>
                <line x1="100" y1="480" x2="1100" y2="480"/>
                <line x1="100" y1="610" x2="1100" y2="610"/>
              </g>
              <g stroke="#a7bfe0" stroke-opacity="0.65" stroke-width="1.5" stroke-linecap="round">
                <line class="draw cf-axis-v" pathLength="1" x1="100" y1="126" x2="100" y2="750"/>
                <line class="draw cf-axis-h" pathLength="1" x1="100" y1="750" x2="1100" y2="750"/>
              </g>
              <g font-family="Fraunces, Iowan Old Style, Palatino, Georgia, serif" font-style="italic" fill="#d6e3f4">
                <text class="fade cf-axlabel" x="100" y="100" font-size="36" text-anchor="middle">How deep?<tspan dy="10" font-size="21"> s</tspan><tspan dy="4" font-size="17">K</tspan></text>
                <text class="fade cf-axlabel" x="1100" y="800" font-size="36" text-anchor="end">How likely?<tspan dy="10" font-size="21"> p</tspan><tspan dy="4" font-size="17">K</tspan></text>
              </g>
              <rect class="fade cf-box" x="150" y="188" width="900" height="500" rx="10" fill="none" stroke="#b6c9e1" stroke-opacity="0.36" stroke-width="1.5" stroke-dasharray="3 7"/>
              <text class="fade cf-boxlabel" x="176" y="224" font-family="Archivo, sans-serif" font-size="15" letter-spacing="3.5" fill="#94accc">MARGINAL BOUNDS</text>
              <path class="fade cf-pair-fill" d="M170 356 C310 232 520 240 710 352 C845 432 955 540 1050 652 C970 618 865 575 715 535 C525 482 335 440 170 356 Z" fill="url(#cfPairFill)" stroke="none"/>
              <path class="draw cf-pair-stroke" pathLength="1" d="M170 356 C310 232 520 240 710 352 C845 432 955 540 1050 652 C970 618 865 575 715 535 C525 482 335 440 170 356 Z" fill="none" stroke="#7ea4dd" stroke-width="2" stroke-opacity="0.85"/>
              <text class="fade cf-pair-label" x="430" y="228" font-family="Archivo, sans-serif" font-size="18.5" letter-spacing="4" fill="#a8bfdf">PUT PAIR</text>
              <path class="fade cf-eight-fill" d="M255 398 C380 298 540 308 690 392 C805 458 895 545 972 618 C900 585 810 552 685 522 C540 487 395 452 255 398 Z" fill="url(#cfEightFill)" stroke="none"/>
              <path class="draw cf-eight-stroke" pathLength="1" d="M255 398 C380 298 540 308 690 392 C805 458 895 545 972 618 C900 585 810 552 685 522 C540 487 395 452 255 398 Z" fill="none" stroke="#9ebfea" stroke-width="2.2" stroke-opacity="0.95"/>
              <text class="fade cf-eight-label" x="580" y="300" font-family="Archivo, sans-serif" font-size="18.5" letter-spacing="4" fill="#bed2ee">LOCAL EIGHT</text>
              <path class="fade cf-wing-fill" d="M348 440 C452 362 575 366 688 424 C782 472 842 532 892 585 C842 565 782 545 688 525 C575 498 462 478 348 440 Z" fill="url(#cfWingFill)" stroke="none"/>
              <path class="draw cf-wing-stroke" pathLength="1" d="M348 440 C452 362 575 366 688 424 C782 472 842 532 892 585 C842 565 782 545 688 525 C575 498 462 478 348 440 Z" fill="none" stroke="url(#cfGoldStroke)" stroke-width="4" stroke-linejoin="round" filter="url(#cfWingGlow)"/>
              <text class="fade cf-wing-label" x="618" y="392" font-family="Archivo, sans-serif" font-size="18.5" letter-spacing="4" fill="#f2cc7c">COMPLETE WING</text>
              <circle class="cf-scenario-halo" cx="652" cy="470" r="58" fill="url(#cfScenarioGlow)"/>
              <circle class="cf-ring" cx="652" cy="470" r="17" fill="none" stroke="#f3c464" stroke-width="1.5"/>
              <circle class="cf-ring cf-ring--outer" cx="652" cy="470" r="17" fill="none" stroke="#f3c464" stroke-width="0.8"/>
              <circle class="fade cf-dot" cx="652" cy="470" r="5.5" fill="#f8d58c"/>
              <text class="fade cf-dot-label" x="682" y="464" font-family="Archivo, sans-serif" font-size="17" letter-spacing="3.5" fill="#edc57a">SCENARIO</text>
              <text class="fade cf-dot-label" x="682" y="486" font-family="Archivo, sans-serif" font-size="17" letter-spacing="3.5" fill="#edc57a">CHECK</text>
            </svg>
            <div class="cf-ed-mobile-key" aria-hidden="true"><span class="pair">Put pair</span><span class="eight">Local eight</span><span class="wing">Complete wing</span></div>
            <div class="cf-ed-plate__footer"><span aria-hidden="true">Nested quote-set constraints</span><button class="cf-ed-replay" type="button" aria-label="Replay the concept figure animation"><span aria-hidden="true">↻</span> Replay</button></div>
          </div>
        </div>
        <figcaption>
          <b>Plate I</b>
          <span>Each point pairs a crash probability with an average depth.
          The gold region shows the combinations consistent with the full put wing.</span>
        </figcaption>
      </figure>
    </div>
    <a class="cf-ed-hero__foot" href="#atlas" aria-label="Read about nested quote sets">
      <span>Geometry of identification</span>
      <span class="cf-ed-hero__foot-line"></span>
      <span>Nested quote sets <i>↓</i></span>
    </a>
  </div>
</section>

<section class="cf-ed-atlas" id="atlas" aria-labelledby="atlas-title">
  <div class="cf-ed-atlas__stage" aria-hidden="true">
    <img class="cf-ed-atlas__sculpture" src="assets/images/hero/frontier-sculpture.svg" width="1600" height="1000" alt="" data-sculpture>
  </div>
  <div class="cf-ed-atlas__inner">
    <p class="cf-ed-atlas__eyebrow">Geometry of identification</p>
    <h2 id="atlas-title">Admissible<br><em>distributions.</em></h2>
    <p class="cf-ed-atlas__lead">Start with two puts, add the nearby strikes, then include the full put wing. Each new quote rules out any distribution that prices the option outside its bid–ask spread.</p>
    <a class="cf-ed-text-link" href="user-guide/quote-sets.html">Quote-set definitions <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>
  </div>
  <div class="cf-ed-atlas__caption"><span>Put pair · Local eight · Complete wing</span><span>Illustration of nested constraints</span></div>
</section>

<section class="cf-ed-start-section">
  <p class="cf-ed-kicker">First calculation</p>
  <h2 class="cf-ed-section-title">From quotes<br><em>to joint bounds.</em></h2>
  <div class="cf-ed-start">
    <div>
      <p>The first example generates its own put quotes. Run it to plot
      the frontier and export the bounds before working with market data.</p>
      <p class="cf-ed-more"><a class="cf-ed-text-link" href="getting-started/first-frontier.html">Plot the first figure <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a></p>
    </div>
    <div class="cf-ed-start__code">
      <div class="cf-ed-code__top" aria-hidden="true"><span>Install from GitHub</span><span>Python ≥ 3.10</span></div>
      <div class="cf-ed-start__codeblock" markdown="1">

```bash
python -m pip install "git+https://github.com/Michaelzh6552/crashfrontier.git"
```

      </div>
      <div class="cf-ed-code__foot" aria-hidden="true"><span>Python</span><span>LP · SOCP · plotting · export</span></div>
    </div>
  </div>
</section>

<section class="cf-ed-notation-section">
  <div class="cf-ed-section-inner">
    <p class="cf-ed-kicker">Notation</p>
    <h2 class="cf-ed-section-title">Probability, loss,<br><em>and conditional depth.</em></h2>
    <div class="cf-ed-notation">
      <article class="cf-ed-notation__item">
        <div class="cf-ed-notation__symbol">p<sub>K</sub></div>
        <h3>Crash probability</h3>
        <p>The probability that the price at expiry, divided by the forward price, falls at or below <var>K</var>.</p>
      </article>
      <article class="cf-ed-notation__item">
        <div class="cf-ed-notation__symbol">L<sub>K</sub></div>
        <h3>Expected loss</h3>
        <p>The average shortfall below <var>K</var> across all outcomes, counting zero above the threshold.</p>
      </article>
      <article class="cf-ed-notation__item">
        <div class="cf-ed-notation__symbol cf-ed-notation__symbol--formula">s<sub>K</sub> = L<sub>K</sub> / p<sub>K</sub></div>
        <h3>Conditional depth</h3>
        <p>The expected loss divided by the crash probability, provided that probability is positive.</p>
      </article>
    </div>
  </div>
</section>

<section class="cf-ed-contents-section">
  <p class="cf-ed-kicker">Package reference</p>
  <h2 class="cf-ed-section-title">Documentation.</h2>
  <nav class="cf-ed-index" aria-label="Choose a task">
    <a class="cf-ed-index__row" href="getting-started/install.html">
      <span class="cf-ed-index__name">Install</span>
      <span class="cf-ed-index__desc">Install the package and choose optional solvers and file formats.</span>
      <span class="cf-ed-index__arrow" aria-hidden="true">→</span>
    </a>
    <a class="cf-ed-index__row" href="getting-started/data.html">
      <span class="cf-ed-index__name">Market data</span>
      <span class="cf-ed-index__desc">Read quotes from files or a pandas DataFrame.</span>
      <span class="cf-ed-index__arrow" aria-hidden="true">→</span>
    </a>
    <a class="cf-ed-index__row" href="getting-started/read-the-chart.html">
      <span class="cf-ed-index__name">Read the figure</span>
      <span class="cf-ed-index__desc">Units, inner and outer sets, and conditional depth.</span>
      <span class="cf-ed-index__arrow" aria-hidden="true">→</span>
    </a>
    <a class="cf-ed-index__row" href="user-guide/physical.html">
      <span class="cf-ed-index__name">Physical measure</span>
      <span class="cf-ed-index__desc">Use the γ=1 or γ=2 power-utility pricing kernel.</span>
      <span class="cf-ed-index__arrow" aria-hidden="true">→</span>
    </a>
    <a class="cf-ed-index__row" href="examples/index.html">
      <span class="cf-ed-index__name">Examples</span>
      <span class="cf-ed-index__desc">Reproduce the synthetic example or use your own SPX quotes.</span>
      <span class="cf-ed-index__arrow" aria-hidden="true">→</span>
    </a>
    <a class="cf-ed-index__row" href="developer-guide/index.html">
      <span class="cf-ed-index__name">Methods</span>
      <span class="cf-ed-index__desc">Data pipeline, LP/SOCP programs, and reconstruction.</span>
      <span class="cf-ed-index__arrow" aria-hidden="true">→</span>
    </a>
  </nav>
</section>

<section class="cf-ed-papers-section">
  <div class="cf-ed-section-inner">
    <p class="cf-ed-kicker">Research</p>
    <h2 class="cf-ed-section-title">Associated<br><em>publications.</em></h2>
    <div class="cf-ed-papers">
      <article class="cf-ed-paper cf-ed-paper--lead">
        <span class="cf-ed-paper__status"><i></i> Published article</span>
        <span class="cf-ed-paper__journal">Finance Research Letters</span>
        <h3 class="cf-ed-paper__title">
          <a href="https://doi.org/10.1016/j.frl.2026.111165">The Physical<br>Crash Frontier</a>
        </h3>
        <p class="cf-ed-paper__sub">What Finite Option Quotes Can and Cannot Reveal<br> Jirong Zhuang · Volume 115 · January 2027 · Article 111165</p>
        <div class="cf-ed-paper__meta">
          <a href="https://doi.org/10.1016/j.frl.2026.111165">Read the article <span aria-hidden="true">↗</span></a>
          <a href="https://arxiv.org/abs/2608.23274">arXiv preprint</a>
        </div>
      </article>
      <article class="cf-ed-paper">
        <span class="cf-ed-paper__status">Companion preprint</span>
        <span class="cf-ed-paper__journal">The risk-neutral foundation</span>
        <h3 class="cf-ed-paper__title">
          <a href="https://arxiv.org/abs/2607.25353">The Risk-Neutral<br>Crash Frontier</a>
        </h3>
        <p class="cf-ed-paper__sub">Sharp Joint Bounds on Crash Probability and Conditional Depth from Option Bid-Ask Quotes<br> Jirong Zhuang · arXiv:2607.25353</p>
        <div class="cf-ed-paper__meta">
          <a href="https://arxiv.org/abs/2607.25353">Read on arXiv <span aria-hidden="true">↗</span></a>
        </div>
      </article>
    </div>
    <p class="cf-ed-more cf-ed-papers__citation">
      <a class="cf-ed-text-link" href="reference/papers.html">Cite the research <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></a>
    </p>
  </div>
</section>

<div class="cf-ed-colophon">
  <span>Crash Frontier · MIT License</span>
  <span>Jirong Zhuang</span>
  <span>Python ≥ 3.10</span>
</div>

</div>
