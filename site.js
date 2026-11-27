(function () {
  var toggle = document.querySelector('.nav-toggle');
  var navLinks = document.querySelector('.nav-links');

  if (toggle && navLinks) {
    toggle.addEventListener('click', function () {
      var open = navLinks.classList.toggle('open');
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && navLinks.classList.contains('open')) {
        navLinks.classList.remove('open');
        toggle.setAttribute('aria-expanded', 'false');
        toggle.focus();
      }
    });
  }

  var lightbox = document.getElementById('lightbox');
  if (!lightbox) return;

  var lightboxImg = document.getElementById('lightbox-img');
  var closeBtn = lightbox.querySelector('.lightbox-close');
  var prevBtn = lightbox.querySelector('.lightbox-prev');
  var nextBtn = lightbox.querySelector('.lightbox-next');
  var items = Array.prototype.slice.call(document.querySelectorAll('.gallery-item'));
  var currentIndex = -1;
  var trigger = null;

  function open(src, alt, el, withNav) {
    trigger = el || document.activeElement;
    lightboxImg.src = src;
    lightboxImg.alt = alt || '';
    prevBtn.style.display = withNav ? '' : 'none';
    nextBtn.style.display = withNav ? '' : 'none';
    lightbox.classList.add('active');
    document.body.style.overflow = 'hidden';
    closeBtn.focus();
  }

  function close() {
    lightbox.classList.remove('active');
    document.body.style.overflow = '';
    if (trigger && typeof trigger.focus === 'function') trigger.focus();
    trigger = null;
  }

  function showItem(i) {
    currentIndex = (i + items.length) % items.length;
    var img = items[currentIndex].querySelector('img');
    lightboxImg.src = img.src;
    lightboxImg.alt = img.alt;
  }

  items.forEach(function (item, i) {
    var img = item.querySelector('img');
    item.setAttribute('role', 'button');
    item.setAttribute('tabindex', '0');
    if (!item.hasAttribute('aria-label')) {
      item.setAttribute('aria-label', 'Enlarge: ' + (img && img.alt ? img.alt : 'photo'));
    }
    item.addEventListener('click', function () {
      currentIndex = i;
      open(img.src, img.alt, item, items.length > 1);
    });
    item.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        item.click();
      }
    });
  });

  lightbox.addEventListener('click', function (e) {
    if (e.target === lightbox) close();
  });
  closeBtn.addEventListener('click', close);
  prevBtn.addEventListener('click', function () { showItem(currentIndex - 1); });
  nextBtn.addEventListener('click', function () { showItem(currentIndex + 1); });

  document.addEventListener('keydown', function (e) {
    if (!lightbox.classList.contains('active')) return;
    if (e.key === 'Escape') {
      close();
    } else if (e.key === 'ArrowLeft' && currentIndex >= 0) {
      showItem(currentIndex - 1);
    } else if (e.key === 'ArrowRight' && currentIndex >= 0) {
      showItem(currentIndex + 1);
    } else if (e.key === 'Tab') {
      var focusable = [closeBtn, prevBtn, nextBtn].filter(function (b) { return b.style.display !== 'none'; });
      var first = focusable[0];
      var last = focusable[focusable.length - 1];
      if (focusable.indexOf(document.activeElement) === -1) {
        e.preventDefault();
        first.focus();
      } else if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });

  window.PingLightbox = {
    show: function (src, alt, el) {
      currentIndex = -1;
      open(src, alt, el, false);
    }
  };
})();
