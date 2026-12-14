/**
 * ReviewLens Content Script
 * Extracts product reviews from active web pages using schema.org markup,
 * semantic review attributes, Indian e-commerce platform selectors,
 * and fallback pattern detection.
 */

/**
 * Site-specific selectors dictionary for e-commerce platforms.
 * Explicitly supports Indian e-commerce platforms:
 * Amazon India (amazon.in), Flipkart (flipkart.com), and Meesho / Generic Indian sites.
 */
const SELECTORS = {
  amazon: {
    // Review card container
    reviewCard: "[data-hook='review'], [id^='customer_review-']",
    // Review content body
    reviewBody: "[data-hook='review-body'] span:not(.a-icon-alt):not(.a-letter-space), [data-hook='review-body'], [data-hook='review-collapsed'] span:not(.a-icon-alt), [data-hook='review-collapsed'], .review-text-content span, .review-text-content, .review-text, span[data-hook='review-body']",
    // Star rating element
    rating: "[data-hook='review-star-rating'], [data-hook='cmps-review-star-rating'], i.a-icon-star",
    // Review submission date
    date: "[data-hook='review-date']",
    // Review title
    title: "[data-hook='review-title']",
    // Reviewer name (used solely to strip author prefix from body text; never emitted)
    author: "[data-hook='genome-widget'] .a-profile-name, .a-profile-name",
    // Media indicators: .review-image-tile, [data-hook="review-image-tile"], video tags
    mediaImage: ".review-image-tile, [data-hook='review-image-tile'], .review-image-tile-section img, [data-hook='review-image-container'] img",
    mediaVideo: "video, [data-hook='review-video'], .cr-video-desktop",
    // Verified purchase badge: [data-hook="avp-badge"] ("Verified Purchase")
    verifiedPurchase: "[data-hook='avp-badge']",
    // Seller card: #merchant-info, #sellerProfileTriggerId
    sellerCard: "#merchant-info, #sellerProfileTriggerId",
    // Seller rating
    sellerRating: "[data-hook='seller-rating'], #seller-rating, .seller-rating, #merchant-info [class*='rating']",
  },
  flipkart: {
    // Review card container: div._27M-vq, div.col._2wzgFH, newer RcXBOT / EPCmJX containers
    reviewCard: "div._27M-vq, div.col._2wzgFH, div._27M-f-, div.RcXBOT, div.col.EPCmJX",
    // Review content body
    reviewBody: "div.t-ZTKy, div._1135gP, div.ZmyHeo",
    // Star rating badge
    rating: "div._3LWZlK, div.XQDdHH",
    // Review date
    date: "p._2sc7ZR, p._2nQfGI",
    // Reviewer name (used solely to strip author prefix from body text; never emitted)
    author: "p._2V5RqD, p._330-kX, div._2V5RqD",
    // Media indicators: div._2tNq8e, img._3kidjx, video thumbnails
    mediaImage: "div._2tNq8e img, img._3kidjx, div._2103do img",
    mediaVideo: "video, [class*='video-thumbnail' i], ._30kQv0, [data-testid*='video']",
    // Verified purchase: ._2mcSum ("Certified Buyer")
    verifiedPurchase: "._2mcSum, [class*='_2mcSum']",
    // Seller card: #sellerName, ._1RLviY
    sellerCard: "#sellerName, ._1RLviY, div._2d4LTz",
    // Seller rating
    sellerRating: "div._3LWZlK, div.XQDdHH, ._1lRcqv",
  },
  meesho: {
    // Review containers
    reviewCard: "div[class*='ReviewCard'], div[class*='CommentContainer'], div[class*='review-card'], div[class*='SupplierReviewCard']",
    // Review content body
    reviewBody: "p[class*='ReviewText'], span[class*='ReviewText'], div[class*='review-text'], p[class*='CommentText']",
    // Rating element
    rating: "div[class*='RatingBadge'], span[class*='RatingBadge'], [class*='rating']",
    // Date
    date: "span[class*='ReviewDate'], span[class*='DateText'], [class*='date']",
    // Reviewer name (used solely to strip author prefix from body text; never emitted)
    author: "span[class*='ReviewerName'], span[class*='AuthorName']",
    // Media indicators: .review-image, img tags within review cards, video tags
    mediaImage: ".review-image, img[class*='ReviewImage'], div[class*='ReviewImages'] img, img.review-image",
    mediaVideo: "video, div[class*='ReviewVideo'], [class*='review-video' i]",
    // Verified purchase
    verifiedPurchase: "span[class*='VerifiedBadge'], [class*='verified' i]",
    // Supplier name / card
    sellerCard: "div[class*='SupplierCard'], div[class*='SupplierInfo'], div[class*='ShopNameContainer'], [class*='supplier-name'], #supplierName",
    // Supplier rating
    sellerRating: "span[class*='SupplierRating'], [class*='rating']",
  },
  generic: {
    // Review containers across global and regional sites (Amazon, Flipkart, Meesho, Myntra, Nykaa, Ajio, Walmart, Target, Best Buy, eBay, AliExpress, Shopify widgets: Judge.me, Loox, Yotpo, Stamped, Okendo, Reviews.io, Trustpilot, etc.)
    reviewCard: [
      "[itemscope][itemtype*='Review']",
      "[itemprop='review']",
      "[data-hook='review']",
      "[class*='review-card' i]",
      "[class*='review-item' i]",
      "[class*='reviewCard' i]",
      "[class*='review_item' i]",
      "[class*='user-review' i]",
      "[class*='customer-review' i]",
      "[class*='detailed-reviews' i] [class*='user-review' i]",
      "[class*='feedback-item' i]",
      ".jdgm-rev",
      ".loox-review",
      ".yotpo-review",
      ".stamped-review",
      ".oke-review",
      ".Review-container",
      "article[data-service-review-card]",
      "article.review",
      "[data-testid*='review' i]",
      "[data-test*='review' i]"
    ].join(", "),
    // Review body
    reviewBody: [
      "[itemprop='reviewBody']",
      "[data-hook='review-body'] span:not(.a-icon-alt):not(.a-letter-space)",
      "[data-hook='review-body']",
      "[data-hook='review-collapsed'] span:not(.a-icon-alt)",
      "[data-hook='review-collapsed']",
      ".review-text-content span",
      ".review-text-content",
      ".review-text",
      ".review-body",
      ".review-content",
      "p.comment",
      "[class*='reviewText' i]",
      "[class*='review-text' i]",
      "[class*='review-desc' i]",
      "[class*='review_body' i]",
      "[class*='reviewBody' i]",
      ".jdgm-rev__body",
      ".loox-review-content",
      ".oke-reviewContent-body",
      "[data-service-review-text-typography]"
    ].join(", "),
    // Rating
    rating: [
      "[itemprop='reviewRating'] [itemprop='ratingValue']",
      "[itemprop='ratingValue']",
      "[data-hook='review-star-rating']",
      "i.a-icon-star",
      "[class*='star-rating' i]",
      "[class*='rating-badge' i]",
      "[class*='rating' i]",
      "[class*='star' i]",
      "[aria-label*='star' i]",
      "[aria-label*='out of 5' i]",
      "[data-testid*='rating' i]"
    ].join(", "),
    // Date
    date: [
      "[itemprop='datePublished']",
      "time",
      "[data-hook='review-date']",
      "[class*='review-date' i]",
      "[class*='date' i]",
      "[class*='time' i]",
      "[data-testid*='date' i]"
    ].join(", "),
    // Author
    author: [
      "[itemprop='author'] [itemprop='name']",
      "[itemprop='author']",
      "[data-hook='genome-widget'] .a-profile-name",
      ".a-profile-name",
      "[class*='author' i]",
      "[class*='reviewer' i]",
      "[class*='profile-name' i]",
      "[class*='user-name' i]"
    ].join(", "),
    // Title
    title: [
      "[data-hook='review-title']",
      "[class*='review-title' i]",
      "[class*='reviewTitle' i]",
      "[class*='review-headline' i]"
    ].join(", "),
    // Media indicators
    mediaImage: [
      ".review-image",
      "img.review-image",
      "[class*='review-image' i]",
      "img[class*='review-photo' i]",
      ".jdgm-rev__pics",
      ".loox-review-photo",
      ".yotpo-review-image",
      "img"
    ].join(", "),
    mediaVideo: "video, [class*='review-video' i], [class*='video' i]",
    // Verified purchase
    verifiedPurchase: [
      "[data-hook='avp-badge']",
      "._2mcSum",
      "[class*='verified' i]",
      "[class*='certified' i]",
      "[class*='buyer' i]"
    ].join(", "),
    // Seller / supplier card
    sellerCard: "#merchant-info, #sellerName, #supplierName, [class*='seller-info' i], [class*='supplier' i], [class*='merchant' i]",
    // Seller / supplier rating
    sellerRating: "[class*='seller-rating' i], [class*='supplier-rating' i], [class*='rating' i]"
  },
};

/**
 * Helper to clean and normalize whitespace from extracted text.
 * Strips any stray HTML tags (e.g. avatar img tags), decodes non-breaking spaces,
 * and collapses multiple whitespace characters.
 * @param {string} str - Raw input string.
 * @returns {string} Trimmed string with collapsed spaces.
 */
function cleanText(str) {
  if (!str) return "";
  return str
    .replace(/<[^>]*>/g, " ")
    .replace(/&nbsp;/gi, " ")
    .replace(/&amp;/gi, "&")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Remove extraneous boilerplate scraped from review cards, such as
 * author profile names, star rating expressions, dates, verification tags,
 * and helpful vote counters.
 *
 * @param {string} rawText - Extracted text string.
 * @param {string} [author] - Optional author name to strip from prefix.
 * @param {string} [title] - Optional review title to strip from prefix if redundant.
 * @returns {string} Clean, isolated review content text.
 */
function sanitizeReviewText(rawText, author = "", title = "") {
  if (!rawText) return "";
  let text = cleanText(rawText);

  // 0. Strip Amazon expander/collapsible accessibility boilerplate
  text = text.replace(/Brief content visible,?\s*double tap to read full content\.?/gi, " ");
  text = text.replace(/Full content visible,?\s*double tap to read brief content\.?/gi, " ");
  text = text.replace(/Double tap to read (?:full|brief) content\.?/gi, " ");

  // 0b. Strip all variants of "Read more", "Read less", "Show more", "Show less", "View more", "See more"
  // Handles glued text like "Read moreRead less", "qualityRead more", separated "Read more / Read less", or trailing "Read more"
  text = text.replace(/(?:^|\b|(?<=[a-z0-9.,!?]))(?:Read|Show|View|See)\s*(?:more|less)(?:[\s/.,-]*(?:Read|Show|View|See)\s*(?:more|less))*(?:$|\b|(?=[A-Z\s.,!?]))/gi, " ");
  text = text.replace(/\bTranslate review to English\b\.?/gi, " ");
  text = text.replace(/\bTranslated by Amazon\b\.?/gi, " ");
  text = text.replace(/\s+/g, " ").trim();

  // 1. Remove author prefix if present (e.g. "bhavan 4 out of 5 stars ...")
  if (author && author.length >= 2) {
    const escapedAuthor = author.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const authorRegex = new RegExp(`^${escapedAuthor}\\s*`, "i");
    text = text.replace(authorRegex, "").trim();
  }

  // Also strip generic author-before-rating patterns (e.g. "bhavan 4 out of 5 stars")
  text = text.replace(/^[A-Za-z0-9_.\s]{2,30}?(?=\s*[1-5](?:\.\d+)?\s*(?:out of|\/)\s*5)/i, "").trim();

  // 2. Strip star rating prefixes (e.g. "4 out of 5 stars", "4.0/5", "5 stars", "5★")
  text = text.replace(/^[1-5](?:\.\d+)?\s*(?:out of|\/)\s*5(?:\s*stars?)?\s*/i, "").trim();
  text = text.replace(/^[1-5]\s*stars?\s*/i, "").trim();
  text = text.replace(/^[1-5]\s*★\s*/i, "").trim();

  // 3. Strip review title prefix if identical to start of text and body continues after it
  if (title && title.length >= 3 && text.toLowerCase().startsWith(title.toLowerCase())) {
    const remainder = text.substring(title.length).trim();
    if (remainder.length >= 3) {
      text = remainder;
    }
  }

  // 4. Strip date expressions at start: "Reviewed in India on 12 October 2026", "Reviewed on ..."
  text = text.replace(/^Reviewed in [A-Za-z\s]+ on \d{1,2}\s+[A-Za-z]+\s+\d{4}\s*/i, "").trim();
  text = text.replace(/^Reviewed on \d{1,2}\s+[A-Za-z]+\s+\d{4}\s*/i, "").trim();
  text = text.replace(/^Reviewed in [A-Za-z\s]+ on [A-Za-z]+\s+\d{1,2},?\s+\d{4}\s*/i, "").trim();
  text = text.replace(/^\d{4}-\d{2}-\d{2}\s*/i, "").trim();

  // 5. Strip "Verified Purchase" / "Certified Buyer" boilerplate at start
  text = text.replace(/^(?:Verified Purchase|Certified Buyer|Helpful|Report abuse|Report)\s*/gi, "").trim();

  // 6. Strip trailing boilerplate (e.g. "X people found this helpful", "Was this review helpful")
  text = text.replace(/\b\d+\s+people found this helpful\b.*$/gi, "").trim();
  text = text.replace(/\bOne person found this helpful\b.*$/gi, "").trim();
  text = text.replace(/\bWas this review helpful to you\?.*$/gi, "").trim();
  text = text.replace(/\bReport abuse\b.*$/gi, "").trim();

  // 7. Strip email addresses to avoid leaking personal identifiers
  text = text.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "[redacted]");

  return text.trim();
}

/**
 * Check whether a DOM element is visible (not hidden via hidden attribute,
 * aria-hidden="true", or display:none / visibility:hidden).
 * Safe in both browser and headless Node/DOM environments without layout.
 * @param {Element|null} el
 * @returns {boolean}
 */
function isElementVisible(el) {
  let curr = el;
  while (curr && curr.nodeType === 1) {
    if (curr.hasAttribute && curr.hasAttribute("hidden")) {
      return false;
    }
    if (curr.getAttribute) {
      const ariaHidden = (curr.getAttribute("aria-hidden") || "").toLowerCase();
      if (ariaHidden === "true") return false;
      const inlineStyle = (curr.getAttribute("style") || "").toLowerCase();
      if (/display\s*:\s*none|visibility\s*:\s*hidden/.test(inlineStyle)) {
        return false;
      }
    }
    if (typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
      try {
        const computed = window.getComputedStyle(curr);
        if (computed && (computed.display === "none" || computed.visibility === "hidden")) {
          return false;
        }
      } catch (_) {
        // Ignore computed style errors in mocked environments
      }
    }
    curr = curr.parentElement || null;
  }
  return true;
}

/**
 * Sanitize and normalize a review ID, avoiding personal emails or tracking URLs.
 * @param {string|null|undefined} rawId
 * @param {string} fallbackPrefix
 * @param {number} index
 * @returns {string}
 */
function normalizeReviewId(rawId, fallbackPrefix = "r", index = 0) {
  if (typeof rawId === "string") {
    const trimmed = rawId.trim();
    if (
      trimmed &&
      !trimmed.includes("@") &&
      !/^https?:\/\//i.test(trimmed)
    ) {
      return trimmed.slice(0, 64);
    }
  }
  return `${fallbackPrefix}-${index + 1}`;
}

/**
 * Safely extracts only the actual review body text from a review card element.
 * Isolates the body element and strips out reviewer profile avatars, names,
 * ratings, dates, verified tags, and action buttons.
 *
 * @param {Element} card - Review container DOM element.
 * @param {string} [siteKey] - Key for SELECTORS (amazon, flipkart, meesho, generic).
 * @returns {string} Clean, isolated review body text.
 */
function extractReviewBodyText(card, siteKey = "generic") {
  if (!card) return "";

  const sel = SELECTORS[siteKey] || SELECTORS.generic;

  // Extract author and title first to help clean redundant prefixes
  let author = "";
  let title = "";

  if (sel && sel.author) {
    const aEl = card.querySelector(sel.author);
    if (aEl) author = cleanText(aEl.textContent);
  }
  if (!author) {
    const aEl = card.querySelector(".a-profile-name, [data-hook='genome-widget'] .a-profile-name, [class*='author' i]");
    if (aEl) author = cleanText(aEl.textContent);
  }

  if (sel && sel.title) {
    const tEl = card.querySelector(sel.title);
    if (tEl) title = cleanText(tEl.textContent);
  }

  // 1. Try dedicated body selector
  let bodyEl = null;
  if (sel && sel.reviewBody) {
    bodyEl = card.querySelector(sel.reviewBody);
  }

  // Cross-site fallback selectors
  if (!bodyEl) {
    bodyEl = card.querySelector(
      "[data-hook='review-body'] span:not(.a-icon-alt), [data-hook='review-body'], " +
      "[data-hook='review-collapsed'] span:not(.a-icon-alt), [data-hook='review-collapsed'], " +
      ".review-text-content span, .review-text-content, .review-text, span[data-hook='review-body'], " +
      "[itemprop='reviewBody'], div.t-ZTKy, div._1135gP, p[class*='ReviewText'], div[class*='review-text']"
    );
  }

  if (bodyEl) {
    const bodyClone = bodyEl.cloneNode(true);
    const junkInBody = bodyClone.querySelectorAll(
      ".a-icon-alt, .a-letter-space, .a-expander-prompt, .a-expander-header, " +
      "[class*='expander-prompt' i], [class*='expander-header' i], " +
      "[class*='read-more' i], [class*='readMore' i], [class*='show-more' i], [class*='showMore' i], " +
      "[data-action='a-expander-toggle'], .cr-original-review-content, .cr-translate-this-review-section, " +
      "button, script, style, svg, img, video"
    );
    junkInBody.forEach((el) => el.remove());
    const inlineTags = bodyClone.querySelectorAll("span, a, p, div, br");
    inlineTags.forEach((t) => {
      t.after(document.createTextNode(" "));
    });
    const raw = cleanText(bodyClone.textContent);
    const sanitized = sanitizeReviewText(raw, author, title);
    if (sanitized.length >= 3) {
      return sanitized;
    }
  }

  // 2. Fallback: clone card and remove all known metadata elements
  const cardClone = card.cloneNode(true);
  const metadataSelectors = [
    "[data-hook='genome-widget']", ".a-profile", ".a-profile-avatar", ".a-profile-name",
    "[class*='author' i]", "[class*='profile' i]", "[class*='avatar' i]",
    "[data-hook='review-star-rating']", "[data-hook='cmps-review-star-rating']",
    "i.a-icon-star", ".a-icon-alt", "[class*='rating' i]", "[class*='star' i]",
    "[data-hook='review-date']", "[class*='date' i]", "time",
    "[data-hook='review-title']", "[class*='title' i]",
    "[data-hook='avp-badge']", "[class*='verified' i]", "[class*='certified' i]",
    "[data-hook='helpful-vote-statement']", "[data-hook='review-voting-widget']",
    "[class*='helpful' i]", "button", "form", "a[href*='report']",
    ".a-expander-prompt", ".a-expander-header", "[class*='expander-prompt' i]", "[class*='expander-header' i]",
    "[data-action='a-expander-toggle']", ".cr-original-review-content",
    "img", "svg", "video", "script", "style"
  ].join(", ");

  const toRemove = cardClone.querySelectorAll(metadataSelectors);
  toRemove.forEach((el) => el.remove());

  const fallbackText = cleanText(cardClone.textContent);
  return sanitizeReviewText(fallbackText, author, title);
}

/**
 * Attempt to parse a numerical rating (1.0 to 5.0) from text or element attributes.
 * @param {Element|string|number} input - DOM element, text string, or number.
 * @returns {number|null} Parsed rating float, or null if unparseable.
 */
function parseRating(input) {
  if (input === null || input === undefined) return null;

  if (typeof input === "number") {
    return input >= 1.0 && input <= 5.0 ? Math.round(input * 10) / 10 : null;
  }

  let textToScan = "";
  if (typeof input === "string") {
    textToScan = input;
  } else if (input.nodeType) {
    textToScan = [
      input.getAttribute("content"),
      input.getAttribute("aria-label"),
      input.getAttribute("title"),
      input.getAttribute("data-rating"),
      input.textContent,
    ]
      .filter(Boolean)
      .join(" ");
  }

  if (!textToScan) return null;

  // Pattern: "4.0 out of 5 stars", "4.5 out of 5", "5/5"
  const outOfMatch = textToScan.match(/([1-5](?:\.\d+)?)\s*(?:out of|\/)\s*5(?:\.0)?/i);
  if (outOfMatch) {
    const val = parseFloat(outOfMatch[1]);
    if (!isNaN(val) && val >= 1.0 && val <= 5.0) return Math.round(val * 10) / 10;
  }

  // Pattern: "5 stars", "4.5 star"
  const starMatch = textToScan.match(/([1-5](?:\.\d+)?)\s*stars?/i);
  if (starMatch) {
    const val = parseFloat(starMatch[1]);
    if (!isNaN(val) && val >= 1.0 && val <= 5.0) return Math.round(val * 10) / 10;
  }

  // Pattern: Number with star symbol, e.g. "4.4 ★" or "★ 4.4" or "4.4 *"
  const starWithNumMatch = textToScan.match(/(?:[★*]\s*)?([1-5](?:\.\d+)?)\s*[★*]/);
  if (starWithNumMatch) {
    const val = parseFloat(starWithNumMatch[1]);
    if (!isNaN(val) && val >= 1.0 && val <= 5.0) return Math.round(val * 10) / 10;
  }

  // Pattern: Unicode stars count: ★★★★☆ (only if 2+ stars present)
  const filledStars = (textToScan.match(/[★]/g) || []).length;
  if (filledStars >= 2 && filledStars <= 5) {
    return filledStars;
  }

  // Pattern: Single standalone rating number like "4.5" or "5"
  const singleMatch = textToScan.trim().match(/^([1-5](?:\.\d+)?)$/);
  if (singleMatch) {
    const val = parseFloat(singleMatch[1]);
    if (!isNaN(val) && val >= 1.0 && val <= 5.0) return Math.round(val * 10) / 10;
  }

  return null;
}

/**
 * Attempt to parse a date string into an ISO 8601 (YYYY-MM-DD) formatted string.
 * @param {Element|string} input - DOM element or text string.
 * @returns {string|null} ISO date string (YYYY-MM-DD), or null if unparseable.
 */
function parseDate(input) {
  if (!input) return null;

  let raw = "";
  if (typeof input === "string") {
    raw = input;
  } else if (input.nodeType) {
    raw =
      input.getAttribute("datetime") ||
      input.getAttribute("content") ||
      input.textContent ||
      "";
  }

  const text = cleanText(raw);
  if (!text) return null;

  // Direct ISO match (YYYY-MM-DD)
  const isoMatch = text.match(/\b(\d{4})-(\d{2})-(\d{2})\b/);
  if (isoMatch) {
    return `${isoMatch[1]}-${isoMatch[2]}-${isoMatch[3]}`;
  }

  // Remove common prefix phrases like "Reviewed in India on", "Reviewed on", "Date:", "on"
  const stripped = text
    .replace(/^(reviewed in [^on]+ on|reviewed on|posted on|date:?)\s*/i, "")
    .trim();

  // Try Date constructor
  const parsed = new Date(stripped);
  if (!isNaN(parsed.getTime())) {
    const year = parsed.getUTCFullYear();
    // Validate reasonable review year boundary
    if (year >= 2000 && year <= 2035) {
      return parsed.toISOString().split("T")[0];
    }
  }

  return null;
}

/**
 * Helper to locate the closest containing container for a review element.
 * @param {Element} el - DOM element representing review text.
 * @returns {Element} Review card container or parent.
 */
function findReviewContainer(el) {
  return (
    el.closest(
      "[itemscope][itemtype*='Review'], [itemprop='review'], [data-hook='review'], div._27M-vq, div.col._2wzgFH, [class*='ReviewCard'], [class*='review-item' i], [class*='review-card' i], article, li"
    ) || el.parentElement
  );
}

/**
 * Extract rating and date from an enclosing review container element.
 * @param {Element} container - Container element.
 * @returns {{ rating: number|null, date: string|null }}
 */
function extractMetaFromContainer(container) {
  if (!container) return { rating: null, date: null };

  // Rating search
  let rating = null;
  const ratingEl = container.querySelector(
    "[itemprop='reviewRating'] [itemprop='ratingValue'], [itemprop='ratingValue'], [itemprop='reviewRating'], " +
      "[data-hook*='rating'], [data-hook*='star'], div._3LWZlK, div.XQDdHH, " +
      "[aria-label*='out of 5' i], [aria-label*='star' i], [class*='rating' i], [class*='star' i]"
  );
  if (ratingEl) {
    rating = parseRating(ratingEl);
  }

  // Date search
  let date = null;
  const dateEl = container.querySelector(
    "[itemprop='datePublished'], time, [data-hook*='date'], p._2sc7ZR, p._2nQfGI, span[class*='Date'], [class*='date' i]"
  );
  if (dateEl) {
    date = parseDate(dateEl);
  }

  return { rating, date };
}

/**
 * Extract media indicators (photos/videos) and verified purchase status from a review card container.
 * Supports Amazon India (.review-image-tile, video tags, avp-badge),
 * Flipkart (div._2tNq8e, img._3kidjx, video thumbnails, ._2mcSum),
 * and Meesho / Generic sites (.review-image, img tags within cards, video tags).
 *
 * @param {Element} container - The DOM element containing the review.
 * @returns {{ has_images: boolean, has_video: boolean, verified_purchase: boolean }}
 */
function extractIndicatorsFromContainer(container, mode = "platform") {
  let has_images = false;
  let has_video = false;
  let verified_purchase = mode === "platform" ? false : null;

  if (!container || !container.querySelector) {
    return { has_images: null, has_video: null, verified_purchase: null };
  }

  // 1. Photo / Image indicators
  // Amazon India: .review-image-tile, [data-hook="review-image-tile"], [data-hook*="image-tile"]
  // Flipkart: div._2tNq8e, img._3kidjx, div._2103do img
  // Meesho / Generic: .review-image, img.review-image, img[class*='ReviewImage'], img[class*='review-image']
  const explicitImageSelectors = [
    ".review-image-tile",
    "[data-hook='review-image-tile']",
    "[data-hook*='image-tile']",
    "div._2tNq8e",
    "img._3kidjx",
    ".review-image",
    "img.review-image",
    "img[class*='ReviewImage']",
    "[class*='review-image' i]",
    "[data-hook='review-image-container'] img",
    "div._2103do img",
    "[class*='ReviewImages'] img",
  ].join(", ");

  if (container.querySelector(explicitImageSelectors)) {
    has_images = true;
  } else {
    // Scan all img tags in the card, filtering out profile avatars and star icons
    const allImgs = container.querySelectorAll("img");
    for (const img of allImgs) {
      const cls = (img.className || "").toLowerCase();
      const alt = (img.getAttribute("alt") || "").toLowerCase();
      const src = (img.getAttribute("src") || "").toLowerCase();
      const parentCls = (img.parentElement?.className || "").toLowerCase();

      const isAvatarOrIcon =
        cls.includes("avatar") ||
        cls.includes("profile") ||
        cls.includes("icon") ||
        cls.includes("star") ||
        parentCls.includes("avatar") ||
        parentCls.includes("profile") ||
        parentCls.includes("rating") ||
        alt.includes("avatar") ||
        alt.includes("profile") ||
        alt.includes("star") ||
        src.includes("avatar");

      if (!isAvatarOrIcon) {
        has_images = true;
        break;
      }
    }
  }

  // 2. Video indicators
  // Amazon India: video tags, [data-hook="review-video"], .cr-video-desktop
  // Flipkart: video thumbnails, div._30kQv0, [data-testid*='video'], video tags
  // Meesho / Generic: video tags, [class*='review-video'], [class*='video' i]
  const explicitVideoSelectors = [
    "video",
    "[data-hook='review-video']",
    ".cr-video-desktop",
    "div._30kQv0",
    "[class*='video-thumbnail' i]",
    "[class*='videoThumbnail' i]",
    "[class*='review-video' i]",
    "[class*='ReviewVideo' i]",
    "[data-testid*='video' i]",
    "div._2tNq8e[data-type*='video']",
  ].join(", ");

  if (container.querySelector(explicitVideoSelectors)) {
    has_video = true;
  }

  // 3. Verified Purchase indicator
  // Amazon India: [data-hook="avp-badge"] ("Verified Purchase")
  // Flipkart: ._2mcSum ("Certified Buyer")
  // Meesho / Generic: span.VerifiedBadge, [class*='verified' i], [class*='certified' i]
  const explicitVerifiedEl = container.querySelector(
    "[data-hook='avp-badge'], ._2mcSum, span[class*='VerifiedBadge'], [class*='verified-purchase' i], [class*='certified-buyer' i]"
  );
  if (explicitVerifiedEl) {
    verified_purchase = true;
  } else {
    // Check text for common verification keywords
    const text = container.textContent || "";
    if (
      /\bverified\s+purchase\b/i.test(text) ||
      /\bcertified\s+buyer\b/i.test(text) ||
      /\bverified\s+buyer\b/i.test(text)
    ) {
      verified_purchase = true;
    }
  }

  return { has_images, has_video, verified_purchase };
}

/**
 * Detect platform key from window.location.hostname when available.
 * @returns {"amazon"|"flipkart"|"meesho"|"unknown"}
 */
function detectHostPlatform() {
  try {
    const host =
      typeof window !== "undefined" && window.location && window.location.hostname
        ? window.location.hostname.toLowerCase()
        : "";
    if (host.includes("amazon.")) return "amazon";
    if (host.includes("flipkart.")) return "flipkart";
    if (host.includes("meesho.")) return "meesho";
  } catch (_) {
    // Ignore in non-browser environments
  }
  return "unknown";
}

/**
 * Extract seller/merchant/supplier information from the page.
 * Supports Amazon India (#merchant-info, #sellerProfileTriggerId),
 * Flipkart (#sellerName, ._1RLviY), and Meesho / Generic Indian sites
 * (#supplierName, .SupplierCard, .supplier-name).
 *
 * @param {Document|Element} [root=document] - Root DOM node to search within.
 * @returns {{ name: string|null, rating: number|null, platform: string } | null}
 */
function extractSellerInfo(root = (typeof document !== "undefined" ? document : null)) {
  if (!root || !root.querySelector) return null;

  const extractAmazonSeller = () => {
    const amazonSellerTrigger = root.querySelector(SELECTORS.amazon.sellerCard);
    if (!amazonSellerTrigger) return null;

    let name = "";
    const profileTrigger = root.querySelector("#sellerProfileTriggerId");
    if (profileTrigger && cleanText(profileTrigger.textContent)) {
      name = cleanText(profileTrigger.textContent);
    } else {
      const merchantInfo = root.querySelector("#merchant-info") || amazonSellerTrigger;
      const mText = cleanText(merchantInfo.textContent);
      const soldByMatch = mText.match(/(?:sold by|ships from and sold by)\s+([^.\n,]+?)(?:\s+and\s+|\.|$)/i);
      name = soldByMatch ? cleanText(soldByMatch[1]) : mText;
    }

    let rating = null;
    const ratingEl = root.querySelector(SELECTORS.amazon.sellerRating);
    if (ratingEl) {
      rating = parseRating(ratingEl);
    } else {
      const merchantInfo = root.querySelector("#merchant-info");
      if (merchantInfo) {
        rating = parseRating(merchantInfo.textContent);
      }
    }

    name = name.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "").trim();
    if (!name && typeof rating !== "number") return null;
    return {
      name: name || null,
      rating: typeof rating === "number" ? rating : null,
      platform: "amazon",
    };
  };

  const extractFlipkartSeller = () => {
    const flipkartSeller = root.querySelector(SELECTORS.flipkart.sellerCard);
    if (!flipkartSeller) return null;

    let rating = null;
    const ratingEl = flipkartSeller.querySelector(SELECTORS.flipkart.sellerRating);
    if (ratingEl) {
      rating = parseRating(ratingEl);
    }

    let name = "";
    const innerNameSpan = flipkartSeller.querySelector("span > span, a");
    if (innerNameSpan && !innerNameSpan.querySelector(SELECTORS.flipkart.sellerRating)) {
      name = cleanText(innerNameSpan.textContent);
    }

    if (!name) {
      const clone = flipkartSeller.cloneNode(true);
      const badges = clone.querySelectorAll(SELECTORS.flipkart.sellerRating + ", svg, path");
      badges.forEach((b) => b.remove());
      name = cleanText(clone.textContent);
    }

    name = name.replace(/^(seller|sold by):?\s*/i, "").trim();
    name = name.replace(/\s+\d+\s+(?:days?|months?)\s+.*$/i, "").trim();
    name = name.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "").trim();

    if (!name && typeof rating !== "number") return null;
    return {
      name: name || null,
      rating: typeof rating === "number" ? rating : null,
      platform: "flipkart",
    };
  };

  const extractMeeshoSeller = () => {
    const meeshoSeller = root.querySelector(SELECTORS.meesho.sellerCard);
    if (!meeshoSeller) return null;

    let rating = null;
    const ratingEl = meeshoSeller.querySelector(SELECTORS.meesho.sellerRating);
    if (ratingEl) {
      rating = parseRating(ratingEl);
    }

    let name = "";
    const nameEl = meeshoSeller.querySelector(
      "[class*='supplier-name' i], [class*='ShopName' i], span:first-child"
    );
    if (nameEl) {
      name = cleanText(nameEl.textContent);
    } else {
      const clone = meeshoSeller.cloneNode(true);
      const badges = clone.querySelectorAll(SELECTORS.meesho.sellerRating);
      badges.forEach((b) => b.remove());
      name = cleanText(clone.textContent);
    }

    name = name.replace(/^(supplier|seller|sold by|store):?\s*/i, "").trim();
    name = name.replace(/[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g, "").trim();

    if (!name && typeof rating !== "number") return null;
    return {
      name: name || null,
      rating: typeof rating === "number" ? rating : null,
      platform: "meesho",
    };
  };

  const hostPlatform = detectHostPlatform();
  const order =
    hostPlatform === "flipkart"
      ? [extractFlipkartSeller, extractAmazonSeller, extractMeeshoSeller]
      : hostPlatform === "meesho"
        ? [extractMeeshoSeller, extractAmazonSeller, extractFlipkartSeller]
        : [extractAmazonSeller, extractFlipkartSeller, extractMeeshoSeller];

  for (const fn of order) {
    const info = fn();
    if (info) return info;
  }

  return null;
}

/**
 * Extract Amazon India review cards.
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractAmazonReviews(seenElements = new Set()) {
  const reviews = [];
  const amazonCards = document.querySelectorAll(SELECTORS.amazon.reviewCard);
  amazonCards.forEach((card, idx) => {
    if (seenElements.has(card) || !isElementVisible(card)) return;
    seenElements.add(card);

    const text = extractReviewBodyText(card, "amazon");
    if (text.length >= 4) {
      const meta = extractMetaFromContainer(card);
      const indicators = extractIndicatorsFromContainer(card, "platform");
      const item = {
        id: normalizeReviewId(card.id || card.getAttribute("data-review-id"), "amz", idx),
        text,
        rating: meta.rating,
        date: meta.date,
        has_images: indicators.has_images,
        has_video: indicators.has_video,
        verified_purchase: indicators.verified_purchase,
      };
      registerReviewDomElement(item.id, card, text);
      reviews.push(item);
    }
  });
  return reviews;
}

/**
 * Extract Flipkart review cards.
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractFlipkartReviews(seenElements = new Set()) {
  const reviews = [];
  const flipkartCards = document.querySelectorAll(SELECTORS.flipkart.reviewCard);
  flipkartCards.forEach((card, idx) => {
    // If card is an outer container div._27M-vq that contains div.col._2wzgFH, skip outer to avoid duplicate
    if (card.matches && card.matches("div._27M-vq") && card.querySelector("div.col._2wzgFH")) {
      return;
    }
    const fullContainer = card.closest("div._27M-vq") || card;
    if (seenElements.has(fullContainer) || seenElements.has(card) || !isElementVisible(fullContainer)) {
      return;
    }
    seenElements.add(fullContainer);
    seenElements.add(card);

    const text = extractReviewBodyText(fullContainer, "flipkart");
    if (text.length >= 4) {
      const meta = extractMetaFromContainer(fullContainer);
      const indicators = extractIndicatorsFromContainer(fullContainer, "platform");
      const item = {
        id: normalizeReviewId(card.id || fullContainer.id, "fk", idx),
        text,
        rating: meta.rating,
        date: meta.date,
        has_images: indicators.has_images,
        has_video: indicators.has_video,
        verified_purchase: indicators.verified_purchase,
      };
      registerReviewDomElement(item.id, fullContainer, text);
      reviews.push(item);
    }
  });
  return reviews;
}

/**
 * Extract Meesho review cards.
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractMeeshoReviews(seenElements = new Set()) {
  const reviews = [];
  const meeshoCards = document.querySelectorAll(SELECTORS.meesho.reviewCard);
  meeshoCards.forEach((card, idx) => {
    if (seenElements.has(card) || !isElementVisible(card)) return;
    if (card.closest(SELECTORS.amazon.reviewCard) || card.closest(SELECTORS.flipkart.reviewCard)) {
      return;
    }
    seenElements.add(card);

    const text = extractReviewBodyText(card, "meesho");
    if (text.length >= 4) {
      const meta = extractMetaFromContainer(card);
      const indicators = extractIndicatorsFromContainer(card, "platform");
      const item = {
        id: normalizeReviewId(card.id, "msh", idx),
        text,
        rating: meta.rating,
        date: meta.date,
        has_images: indicators.has_images,
        has_video: indicators.has_video,
        verified_purchase: indicators.verified_purchase,
      };
      registerReviewDomElement(item.id, card, text);
      reviews.push(item);
    }
  });
  return reviews;
}

/**
 * Extract reviews using generic cross-site card selectors (excluding Amazon/Flipkart/Meesho cards).
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractFromGenericSelectors(seenElements = new Set()) {
  const reviews = [];
  const crossSiteCards = document.querySelectorAll(SELECTORS.generic.reviewCard);
  crossSiteCards.forEach((card, idx) => {
    if (seenElements.has(card) || !isElementVisible(card)) return;
    if (
      card.closest(SELECTORS.amazon.reviewCard) ||
      card.closest(SELECTORS.flipkart.reviewCard) ||
      card.closest(SELECTORS.meesho.reviewCard)
    ) {
      return;
    }
    seenElements.add(card);

    const text = extractReviewBodyText(card, "generic");
    if (text.length >= 4) {
      const meta = extractMetaFromContainer(card);
      const indicators = extractIndicatorsFromContainer(card, "generic");
      const item = {
        id: normalizeReviewId(card.id, "gen", idx),
        text,
        rating: meta.rating,
        date: meta.date,
        has_images: indicators.has_images,
        has_video: indicators.has_video,
        verified_purchase: indicators.verified_purchase,
      };
      registerReviewDomElement(item.id, card, text);
      reviews.push(item);
    }
  });
  return reviews;
}

/**
 * Extract reviews using platform-specific selectors (Amazon India, Flipkart, Meesho)
 * and cross-site generic cards.
 *
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractFromPlatformSelectors(seenElements = new Set()) {
  const reviews = [];
  reviews.push(...extractAmazonReviews(seenElements));
  reviews.push(...extractFlipkartReviews(seenElements));
  reviews.push(...extractMeeshoReviews(seenElements));
  reviews.push(...extractFromGenericSelectors(seenElements));
  return reviews;
}

/**
 * Strategy 1 (Structured data first): Extract reviews from JSON-LD scripts and schema.org microdata blocks.
 * Uses null for unknown metadata fields (e.g. verification or media when absent from JSON-LD).
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractFromSchema(seenElements = new Set()) {
  const reviews = [];
  let ldCount = 0;

  // a1. JSON-LD scripts
  const scripts = document.querySelectorAll('script[type="application/ld+json"]');
  scripts.forEach((script) => {
    try {
      const data = JSON.parse(script.textContent || "{}");
      const collectFromObj = (obj) => {
        if (!obj || typeof obj !== "object") return;

        // Check if object is a Review
        const type = obj["@type"];
        const isReview =
          type === "Review" || (Array.isArray(type) && type.includes("Review"));

        if (isReview && (obj.reviewBody || obj.description)) {
          const body = sanitizeReviewText(obj.reviewBody || obj.description);
          if (body.length >= 4) {
            let rating = null;
            if (obj.reviewRating) {
              rating = parseRating(
                String(obj.reviewRating.ratingValue ?? obj.reviewRating)
              );
            }
            const date = parseDate(obj.datePublished);
            const hasImages =
              obj.image || (Array.isArray(obj.associatedMedia) && obj.associatedMedia.length > 0)
                ? true
                : null;
            const hasVideo = obj.video ? true : null;
            reviews.push({
              id: normalizeReviewId(obj["@id"] || obj.identifier, "ld", ldCount++),
              text: body,
              rating,
              date,
              has_images: hasImages,
              has_video: hasVideo,
              verified_purchase: null,
            });
          }
        }

        // Recursively inspect 'review' arrays/properties
        if (obj.review) {
          const reviewList = Array.isArray(obj.review) ? obj.review : [obj.review];
          reviewList.forEach((r) => collectFromObj(r));
        }

        // Check '@graph' arrays
        if (Array.isArray(obj["@graph"])) {
          obj["@graph"].forEach((item) => collectFromObj(item));
        }
      };

      if (Array.isArray(data)) {
        data.forEach((item) => collectFromObj(item));
      } else {
        collectFromObj(data);
      }
    } catch (_) {
      // Ignore malformed JSON-LD scripts
    }
  });

  // a2. Schema.org Microdata elements (itemprop="review" or itemtype Review)
  const microdataReviews = document.querySelectorAll(
    "[itemscope][itemtype*='Review'], [itemprop='review']"
  );
  microdataReviews.forEach((card, idx) => {
    if (seenElements.has(card) || !isElementVisible(card)) return;
    seenElements.add(card);

    const meta = extractMetaFromContainer(card);
    const authorEl = card.querySelector("[itemprop='author']");
    const author = authorEl ? cleanText(authorEl.textContent) : "";
    const titleEl = card.querySelector("[itemprop='name'], [itemprop='headline']");
    const title = titleEl ? cleanText(titleEl.textContent) : "";

    const bodyEl = card.querySelector("[itemprop='reviewBody']");
    let rawText = "";
    if (bodyEl) {
      rawText = bodyEl.textContent;
    } else {
      const clone = card.cloneNode(true);
      clone
        .querySelectorAll("[itemprop='author'], [itemprop='datePublished'], [itemprop='reviewRating'], [itemprop='name'], [itemprop='headline']")
        .forEach((el) => el.remove());
      rawText = clone.textContent;
    }
    const text = sanitizeReviewText(rawText, author, title);
    if (text.length < 4) return;

    const indicators = extractIndicatorsFromContainer(card, "schema");
    const item = {
      id: normalizeReviewId(card.id, "r", idx),
      text,
      rating: meta.rating,
      date: meta.date,
      has_images: indicators.has_images,
      has_video: indicators.has_video,
      verified_purchase: indicators.verified_purchase,
    };
    registerReviewDomElement(item.id, card, text);
    reviews.push(item);
  });

  return reviews;
}

/**
 * Strategy 2b: Extract elements with itemprop='reviewBody', or attributes
 * matching review + (body/text/content) like Amazon's data-hook='review-body'.
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractFromSemanticAttributes(seenElements = new Set()) {
  const reviews = [];
  const candidates = document.querySelectorAll(
    "[itemprop='reviewBody'], " +
      "[data-hook*='review'][data-hook*='body'], " +
      "[data-hook*='review'][data-hook*='text'], " +
      "[data-hook*='review'][data-hook*='content'], " +
      "[class*='review' i], " +
      "[id*='review' i], " +
      "[data-hook*='review' i]"
  );

  candidates.forEach((el, idx) => {
    if (!isElementVisible(el)) return;

    // Check if element qualifies as review body
    const isItemprop = el.getAttribute("itemprop") === "reviewBody";
    let matchesAttr = false;

    for (const attr of ["data-hook", "class", "id"]) {
      const val = (el.getAttribute(attr) || "").toLowerCase();
      if (
        val.includes("review") &&
        (val.includes("body") || val.includes("text") || val.includes("content"))
      ) {
        matchesAttr = true;
        break;
      }
    }

    if (!isItemprop && !matchesAttr) return;

    // Filter out buttons, inputs, titles, headers
    const tag = el.tagName.toLowerCase();
    if (["button", "input", "script", "style", "nav", "header"].includes(tag)) {
      return;
    }

    const container = findReviewContainer(el);
    if (
      el.closest(SELECTORS.amazon.reviewCard) ||
      el.closest(SELECTORS.flipkart.reviewCard) ||
      el.closest(SELECTORS.meesho.reviewCard)
    ) {
      return;
    }
    if (container && (seenElements.has(container) || !isElementVisible(container))) {
      return;
    }
    if (container) seenElements.add(container);

    const meta = extractMetaFromContainer(container);
    const indicators = extractIndicatorsFromContainer(container, "generic");

    const text = sanitizeReviewText(el.textContent);
    if (text.length < 4 || text.length > 5000) return;

    const item = {
      id: normalizeReviewId((container && container.id) || el.id, "sem", idx),
      text,
      rating: meta.rating,
      date: meta.date,
      has_images: indicators.has_images,
      has_video: indicators.has_video,
      verified_purchase: indicators.verified_purchase,
    };
    registerReviewDomElement(item.id, container || el, text);
    reviews.push(item);
  });

  return reviews;
}

/**
 * Strategy 4 (Fallback): Inspect repeated sibling blocks containing
 * a star rating pattern plus 10-3000 characters of text.
 * @param {Set<Element>} [seenElements]
 * @returns {Array<object>}
 */
function extractFromRepeatedSiblings(seenElements = new Set()) {
  const reviews = [];
  const starPattern = /([1-5](?:\.\d+)?)\s*(?:out of|\/)\s*5|([1-5](?:\.\d+)?)\s*stars?|[★☆]{1,5}/i;

  // Search all containers with at least 2 children
  const containers = document.querySelectorAll("div, section, ul, ol, main, article");

  for (const container of containers) {
    if (!isElementVisible(container)) continue;
    const children = Array.from(container.children);
    if (children.length < 2) continue;

    const siblingMatches = [];
    for (let i = 0; i < children.length; i++) {
      const child = children[i];
      if (seenElements.has(child) || !isElementVisible(child)) continue;
      const text = cleanText(child.textContent);

      // Check text length constraint (10-3000 chars)
      if (text.length < 10 || text.length > 3000) continue;

      // Check star rating pattern
      const hasRatingPattern =
        starPattern.test(child.textContent) ||
        starPattern.test(child.getAttribute("aria-label") || "") ||
        child.querySelector("[aria-label*='star' i], [class*='star' i], [class*='rating' i]") !== null;

      if (hasRatingPattern) {
        const rating = parseRating(child);
        const date = parseDate(child);
        const indicators = extractIndicatorsFromContainer(child, "generic");

        // Find best text subsegment (e.g. paragraph or block with main review content)
        const paragraphs = Array.from(child.querySelectorAll("p, div, span")).filter(
          (p) => {
            const pText = cleanText(p.textContent);
            return pText.length >= 10 && pText.length <= 3000;
          }
        );

        const reviewText = sanitizeReviewText(
          paragraphs.length > 0 ? paragraphs[0].textContent : text
        );

        if (reviewText.length >= 4) {
          seenElements.add(child);
          const item = {
            id: normalizeReviewId(child.id, "sib", i),
            text: reviewText,
            rating,
            date,
            has_images: indicators.has_images,
            has_video: indicators.has_video,
            verified_purchase: indicators.verified_purchase,
          };
          registerReviewDomElement(item.id, child, reviewText);
          siblingMatches.push(item);
        }
      }
    }

    if (siblingMatches.length >= 2) {
      reviews.push(...siblingMatches);
      break; // Use the first substantial repeating review block
    }
  }

  return reviews;
}

/**
 * Deduplicate reviews by normalized text, cap at 100, and normalize shared schema.
 * Unknown optional values (rating, date, has_images, has_video, verified_purchase) are preserved as null.
 * @param {Array<object>} rawReviews
 * @returns {Array<{id: string, text: string, rating: number|null, date: string|null, has_images: boolean|null, has_video: boolean|null, verified_purchase: boolean|null}>}
 */
function deduplicateAndFormat(rawReviews) {
  const seenTexts = new Set();
  const result = [];

  for (const item of rawReviews) {
    if (!item || !item.text) continue;
    const clean = sanitizeReviewText(item.text);
    if (clean.length < 4) continue;

    const key = clean.toLowerCase();
    if (!seenTexts.has(key)) {
      seenTexts.add(key);

      const rating =
        typeof item.rating === "number" && !isNaN(item.rating) && item.rating >= 1.0 && item.rating <= 5.0
          ? Math.round(item.rating * 10) / 10
          : null;

      const date =
        typeof item.date === "string" && item.date.trim() ? item.date.trim() : null;

      result.push({
        id: normalizeReviewId(item.id, "r", result.length),
        text: clean,
        rating,
        date,
        has_images: typeof item.has_images === "boolean" ? item.has_images : null,
        has_video: typeof item.has_video === "boolean" ? item.has_video : null,
        verified_purchase:
          typeof item.verified_purchase === "boolean" ? item.verified_purchase : null,
      });

      if (result.length >= 100) break;
    }
  }

  return result;
}

/**
 * Main review extraction function.
 * Implements structured-data-first extraction, followed by generic extractors,
 * then site-specific adapters (Amazon India, Flipkart, Meesho), and finally
 * repeated sibling fallback.
 *
 * @returns {{ reviews: Array<object>, seller_info: { name: string|null, rating: number|null, platform: string } | null }}
 */
function extractReviews() {
  const seenElements = new Set();

  // 1. Structured-data-first: JSON-LD and Schema.org Microdata
  const rawReviews = extractFromSchema(seenElements);

  // 2. Generic cross-site card & semantic attribute extraction (when structured data absent)
  if (rawReviews.length === 0) {
    rawReviews.push(...extractFromGenericSelectors(seenElements));
  }
  if (rawReviews.length === 0) {
    rawReviews.push(...extractFromSemanticAttributes(seenElements));
  }

  // 3. Site-specific adapters (Amazon India, Flipkart, Meesho)
  // Run when no generic/structured reviews were found OR to capture site-specific DOM cards
  // not covered by JSON-LD (deduplicated via seenElements & deduplicateAndFormat).
  const hasSiteMarkers = Boolean(
    document.querySelector(
      `${SELECTORS.amazon.reviewCard}, ${SELECTORS.flipkart.reviewCard}, ${SELECTORS.meesho.reviewCard}`
    )
  );
  if (rawReviews.length === 0 || hasSiteMarkers) {
    rawReviews.push(...extractAmazonReviews(seenElements));
    rawReviews.push(...extractFlipkartReviews(seenElements));
    rawReviews.push(...extractMeeshoReviews(seenElements));
  }

  // 4. Final fallback: repeated sibling blocks with star pattern
  if (rawReviews.length === 0) {
    rawReviews.push(...extractFromRepeatedSiblings(seenElements));
  }

  const finalReviews = deduplicateAndFormat(rawReviews);
  const sellerInfo = extractSellerInfo();

  console.log(`[ReviewLens] Extracted ${finalReviews.length} reviews. Seller info:`, sellerInfo);

  return {
    reviews: finalReviews,
    seller_info: sellerInfo,
  };
}

/**
 * Safely extract advertised total review count on the page when visibly present.
 * Returns null when unknown rather than guessing.
 */
function extractAvailableTotalReviewCount(root = (typeof document !== "undefined" ? document : null)) {
  if (!root || typeof root.querySelectorAll !== "function") {
    return null;
  }

  const parseIntSafe = (raw) => {
    if (raw === null || raw === undefined) return null;
    const cleaned = String(raw).replace(/,/g, "").trim();
    const m = cleaned.match(/(\d+)/);
    if (!m) return null;
    const num = Number.parseInt(m[1], 10);
    return Number.isFinite(num) && num >= 0 ? num : null;
  };

  // 1. JSON-LD aggregateRating.reviewCount / ratingCount
  try {
    const scripts = root.querySelectorAll('script[type="application/ld+json"]');
    for (const script of scripts) {
      try {
        const parsed = JSON.parse(script.textContent || "{}");
        const stack = Array.isArray(parsed) ? [...parsed] : [parsed];
        while (stack.length > 0) {
          const item = stack.pop();
          if (!item || typeof item !== "object") continue;
          if (item.aggregateRating && typeof item.aggregateRating === "object") {
            const agg = item.aggregateRating;
            const rc = parseIntSafe(agg.reviewCount ?? agg.ratingCount);
            if (rc !== null && rc > 0) return rc;
          }
          if (Array.isArray(item["@graph"])) {
            stack.push(...item["@graph"]);
          }
        }
      } catch (_) {
        // Ignore invalid JSON-LD
      }
    }
  } catch (_) {
    // Ignore DOM query errors
  }

  // 2. Semantic microdata / explicit attributes
  const attrSelectors = [
    '[itemprop="reviewCount"]',
    '[data-total-reviews]',
  ];
  for (const sel of attrSelectors) {
    try {
      const el = root.querySelector(sel);
      if (!el) continue;
      const val = el.getAttribute("content") || el.getAttribute("data-total-reviews") || el.textContent;
      const num = parseIntSafe(val);
      if (num !== null && num > 0) return num;
    } catch (_) {
      // Ignore
    }
  }

  // 3. Site-specific visible count text (e.g. Amazon/Flipkart/Meesho)
  const countSelectors = [
    '[data-hook="cr-filter-info-review-rating-count"]',
    "#acrCustomerReviewText",
    "._2_R_DZ",
    '[data-testid="review-count"]',
  ];
  for (const sel of countSelectors) {
    try {
      const el = root.querySelector(sel);
      if (!el || !el.textContent) continue;
      const txt = el.textContent.trim();
      const reviewSpecific = txt.match(/(\d[\d,]*)\s+(?:customer\s+)?reviews?\b/i);
      if (reviewSpecific) {
        const num = parseIntSafe(reviewSpecific[1]);
        if (num !== null && num > 0) return num;
      }
      const ratingMatch = txt.match(/(\d[\d,]*)\s+(?:global\s+)?ratings?\b/i);
      if (ratingMatch) {
        const num = parseIntSafe(ratingMatch[1]);
        if (num !== null && num > 0) return num;
      }
    } catch (_) {
      // Ignore
    }
  }

  return null;
}

/**
 * Bounded MutationObserver wrapper around extractReviews() to capture lazy-loaded
 * visible reviews rendered shortly after injection without bypassing access gates.
 *
 * @param {object} [options]
 * @param {number} [options.maxWaitMs=600] - Maximum observation duration (capped at 1500ms).
 * @param {number} [options.idleMs=180] - Resolve early after DOM settles for idleMs.
 * @param {number} [options.maxMutations=40] - Maximum DOM mutations to observe before disconnecting.
 * @returns {Promise<{ reviews: Array<object>, seller_info: object | null }>}
 */
function extractReviewsWithObserver(options = {}) {
  const maxWaitMs = Math.max(0, Math.min(1500, Number(options.maxWaitMs ?? 600)));
  const idleMs = Math.max(50, Math.min(500, Number(options.idleMs ?? 180)));
  const maxMutations = Math.max(1, Math.min(100, Number(options.maxMutations ?? 40)));

  const initial = extractReviews();
  const rootNode = typeof document !== "undefined" ? (document.body || document.documentElement) : null;

  if (
    maxWaitMs === 0 ||
    typeof MutationObserver === "undefined" ||
    !rootNode
  ) {
    return Promise.resolve(initial);
  }

  return new Promise((resolve) => {
    let settled = false;
    let mutationCount = 0;
    let idleTimer = null;
    let hardTimer = null;
    let observer = null;

    const finish = () => {
      if (settled) return;
      settled = true;
      if (idleTimer) clearTimeout(idleTimer);
      if (hardTimer) clearTimeout(hardTimer);
      if (observer) {
        try {
          observer.disconnect();
        } catch (_) {
          // Ignore disconnect errors
        }
      }
      resolve(extractReviews());
    };

    const resetIdleTimer = () => {
      if (idleTimer) clearTimeout(idleTimer);
      idleTimer = setTimeout(finish, idleMs);
    };

    observer = new MutationObserver((mutations) => {
      mutationCount += Array.isArray(mutations) ? mutations.length : 1;
      if (mutationCount >= maxMutations) {
        finish();
        return;
      }
      resetIdleTimer();
    });

    try {
      observer.observe(rootNode, { childList: true, subtree: true });
      hardTimer = setTimeout(finish, maxWaitMs);
      resetIdleTimer();
    } catch (_) {
      finish();
    }
  });
}

// Registry & active state for opt-in non-destructive in-page highlighting (W5.4)
const reviewDomRegistry = new Map();
const highlightState = {
  enabled: false,
  expectedUrl: null,
  results: [],
  reviews: [],
  observer: null,
  debounceTimer: null,
  maxEndTimer: null,
  mutationCount: 0,
  navHandler: null,
};

function registerReviewDomElement(id, element, text) {
  if (!id || !element || !text) return;
  reviewDomRegistry.set(String(id), {
    element,
    normText: cleanText(text).toLowerCase(),
  });
}

function normalizePageUrlForHighlight(rawUrl) {
  if (typeof rawUrl !== "string" || !rawUrl.trim()) return "";
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return `${parsed.origin}${parsed.pathname}`;
    }
    if (parsed.protocol === "file:") {
      return `file://${parsed.pathname}`;
    }
  } catch (_) {
    return rawUrl.split(/[?#]/)[0];
  }
  return rawUrl.split(/[?#]/)[0];
}

function escapeAttrValue(val) {
  return String(val).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}

function collectCandidateHighlightContainers() {
  if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") {
    return [];
  }
  const combinedSelector = [
    SELECTORS.amazon.reviewCard,
    SELECTORS.flipkart.reviewCard,
    SELECTORS.meesho.reviewCard,
    SELECTORS.generic.reviewCard,
    "[itemscope][itemtype*='Review']",
    "[itemprop='review']",
  ].join(", ");

  const seen = new Set();
  const nodes = [];
  document.querySelectorAll(combinedSelector).forEach((el) => {
    const target =
      el.matches && el.matches("div.col._2wzgFH")
        ? el.closest("div._27M-vq") || el
        : el;
    if (!target || seen.has(target) || !isElementVisible(target)) return;
    seen.add(target);
    nodes.push(target);
  });
  return nodes;
}

function isTextConsistentWithElement(element, expectedNormText) {
  if (!element) return false;
  if (!expectedNormText) return true;
  const elNorm = cleanText(element.textContent || "").toLowerCase();
  if (!elNorm) return false;
  if (elNorm.includes(expectedNormText) || expectedNormText.includes(elNorm)) return true;
  const prefix = expectedNormText.slice(0, Math.min(32, expectedNormText.length));
  return prefix.length >= 12 && elNorm.includes(prefix);
}

/**
 * Resolve a review result to its validated DOM element by stable ID or normalized text
 * (never relies on array order alone).
 */
function findMatchingReviewDomElement(resultItem, rawReviewMeta, usedElements = new Set()) {
  if (!resultItem || !resultItem.id || typeof document === "undefined") return null;
  const reviewId = String(resultItem.id).trim();
  const rawText = (rawReviewMeta && rawReviewMeta.text) || resultItem.text || "";
  const expectedNormText = rawText ? cleanText(rawText).toLowerCase() : "";

  // 1. Cached DOM reference from extraction verified as still connected + matching text
  const registered = reviewDomRegistry.get(reviewId);
  if (
    registered &&
    registered.element &&
    !usedElements.has(registered.element) &&
    registered.element.isConnected !== false &&
    isElementVisible(registered.element) &&
    isTextConsistentWithElement(registered.element, expectedNormText || registered.normText)
  ) {
    return registered.element;
  }

  // 2. Stable DOM element ID or data-review-id lookup validated against review text
  if (typeof document.getElementById === "function") {
    const byId = document.getElementById(reviewId);
    if (byId && !usedElements.has(byId) && isElementVisible(byId) && isTextConsistentWithElement(byId, expectedNormText)) {
      return byId;
    }
  }
  if (typeof document.querySelector === "function") {
    try {
      const byAttr = document.querySelector(`[data-review-id="${escapeAttrValue(reviewId)}"]`);
      if (
        byAttr &&
        !usedElements.has(byAttr) &&
        isElementVisible(byAttr) &&
        isTextConsistentWithElement(byAttr, expectedNormText)
      ) {
        return byAttr;
      }
    } catch (_) {
      // Ignore selector syntax issues on unusual IDs
    }
  }

  // 3. Fallback: match visible review container by normalized text equality / prefix overlap
  if (expectedNormText.length >= 12) {
    const candidates = collectCandidateHighlightContainers();
    for (const candidate of candidates) {
      if (usedElements.has(candidate)) continue;
      if (isTextConsistentWithElement(candidate, expectedNormText)) {
        return candidate;
      }
    }
  }

  return null;
}

function resolveSharedClassificationIndicator(rawLabel) {
  if (typeof CONFIG !== "undefined" && typeof CONFIG.getClassificationIndicator === "function") {
    return CONFIG.getClassificationIndicator(rawLabel);
  }
  if (typeof require === "function") {
    try {
      const cfg = require("./config.js");
      if (cfg && typeof cfg.getClassificationIndicator === "function") {
        return cfg.getClassificationIndicator(rawLabel);
      }
    } catch (_) {
      // Fallback when bundled without CommonJS
    }
  }
  const norm = typeof rawLabel === "string" ? rawLabel.trim().toLowerCase() : "";
  if (norm === "suspicious" || norm === "deceptive" || norm === "fake") {
    return {
      key: "suspicious",
      label: "Potentially Deceptive",
      pageLabel: "Potentially deceptive pattern",
      icon: "⚠",
      pageOutlineClass: "reviewlens-highlighted-suspicious",
      pageBadgeClass: "reviewlens-badge-suspicious",
      ariaLabel: "Classification: Potentially deceptive text pattern (statistical estimate, not proof)",
      colors: { bg: "#fee2e2", text: "#991b1b", border: "#fca5a5", accent: "#dc2626" },
    };
  }
  if (norm === "genuine" || norm === "genuine-looking") {
    return {
      key: "genuine",
      label: "Genuine-looking",
      pageLabel: "Pattern appears typical",
      icon: "✓",
      pageOutlineClass: "reviewlens-highlighted-genuine",
      pageBadgeClass: "reviewlens-badge-genuine",
      ariaLabel: "Classification: Genuine-looking pattern estimate (not definitive proof)",
      colors: { bg: "#dcfce7", text: "#14532d", border: "#86efac", accent: "#15803d" },
    };
  }
  return {
    key: "uncertain",
    label: "Uncertain",
    pageLabel: "Uncertain pattern",
    icon: "?",
    pageOutlineClass: "reviewlens-highlighted-uncertain",
    pageBadgeClass: "reviewlens-badge-uncertain",
    ariaLabel: "Classification: Uncertain due to mixed or limited signals (not proof)",
    colors: { bg: "#fef3c7", text: "#78350f", border: "#fcd34d", accent: "#d97706" },
  };
}

function ensureHighlightStylesheet() {
  if (typeof document === "undefined" || typeof document.createElement !== "function") return;
  if (document.getElementById && document.getElementById("reviewlens-highlight-styles")) return;
  const head = document.head || document.documentElement;
  if (!head || typeof head.appendChild !== "function") return;
  const style = document.createElement("style");
  style.id = "reviewlens-highlight-styles";
  style.textContent =
    ".reviewlens-highlighted-suspicious { outline: 2px solid #dc2626 !important; outline-offset: 2px !important; border-radius: 6px !important; }\n" +
    ".reviewlens-highlighted-uncertain { outline: 2px solid #d97706 !important; outline-offset: 2px !important; border-radius: 6px !important; }\n" +
    ".reviewlens-highlighted-genuine { outline: 2px solid #15803d !important; outline-offset: 2px !important; border-radius: 6px !important; }\n" +
    ".reviewlens-inline-badge { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 4px 0 6px; padding: 5px 8px; border-radius: 4px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; font-size: 12px; line-height: 1.35; }\n" +
    ".reviewlens-inline-badge:focus-visible { outline: 2px solid #0369a1; outline-offset: 2px; }\n" +
    ".reviewlens-badge-suspicious { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; border-left: 3px solid #dc2626; }\n" +
    ".reviewlens-badge-uncertain { background: #fef3c7; color: #78350f; border: 1px solid #fcd34d; border-left: 3px solid #d97706; }\n" +
    ".reviewlens-badge-genuine { background: #dcfce7; color: #14532d; border: 1px solid #86efac; border-left: 3px solid #15803d; }\n" +
    ".reviewlens-inline-badge-symbol { font-weight: 800; }\n" +
    ".reviewlens-inline-badge-title { font-weight: 700; }\n" +
    ".reviewlens-inline-badge-reason { opacity: 0.95; }";
  head.appendChild(style);
}

/**
 * Remove all ReviewLens DOM highlights, badges, styles, observers, and navigation listeners.
 */
function clearReviewHighlights() {
  highlightState.enabled = false;
  highlightState.expectedUrl = null;
  highlightState.results = [];
  highlightState.reviews = [];
  highlightState.mutationCount = 0;

  if (highlightState.debounceTimer) {
    clearTimeout(highlightState.debounceTimer);
    highlightState.debounceTimer = null;
  }
  if (highlightState.maxEndTimer) {
    clearTimeout(highlightState.maxEndTimer);
    highlightState.maxEndTimer = null;
  }
  if (highlightState.observer) {
    try {
      highlightState.observer.disconnect();
    } catch (_) {
      // Ignore disconnect errors
    }
    highlightState.observer = null;
  }
  if (highlightState.navHandler && typeof window !== "undefined" && typeof window.removeEventListener === "function") {
    try {
      window.removeEventListener("popstate", highlightState.navHandler);
      window.removeEventListener("hashchange", highlightState.navHandler);
    } catch (_) {
      // Ignore listener cleanup errors
    }
    highlightState.navHandler = null;
  }

  if (typeof document === "undefined" || typeof document.querySelectorAll !== "function") {
    return { success: true, cleared: true };
  }

  document.querySelectorAll('[data-reviewlens-badge="true"]').forEach((badge) => {
    if (typeof badge.remove === "function") {
      badge.remove();
    } else if (badge.parentElement && typeof badge.parentElement.removeChild === "function") {
      badge.parentElement.removeChild(badge);
    }
  });

  document.querySelectorAll(".reviewlens-highlighted-suspicious, [data-reviewlens-id]").forEach((el) => {
    if (el.classList && typeof el.classList.remove === "function") {
      el.classList.remove("reviewlens-highlighted-suspicious");
    }
    if (typeof el.removeAttribute === "function") {
      el.removeAttribute("data-reviewlens-id");
    }
  });

  if (typeof document.getElementById === "function") {
    const styleEl = document.getElementById("reviewlens-highlight-styles");
    if (styleEl && typeof styleEl.remove === "function") {
      styleEl.remove();
    }
  }

  return { success: true, cleared: true };
}

function renderMatchedHighlights(results, rawReviews) {
  if (typeof document === "undefined" || !Array.isArray(results)) {
    return { highlightedCount: 0, matchedIds: [] };
  }

  const rawById = new Map();
  if (Array.isArray(rawReviews)) {
    rawReviews.forEach((rev) => {
      if (rev && rev.id) rawById.set(String(rev.id).trim(), rev);
    });
  }

  const usedElements = new Set();
  const matchedIds = [];

  for (const res of results) {
    if (!res) continue;
    const indicator = resolveSharedClassificationIndicator(res.label);
    if (indicator.key !== "suspicious") continue;
    const revId = res.id ? String(res.id).trim() : "";
    const rawMeta = revId ? rawById.get(revId) : null;
    const targetEl = findMatchingReviewDomElement(res, rawMeta, usedElements);
    if (!targetEl) continue;

    usedElements.add(targetEl);
    matchedIds.push(revId || `matched_${matchedIds.length}`);

    if (targetEl.classList && typeof targetEl.classList.add === "function") {
      targetEl.classList.add(indicator.pageOutlineClass);
    }
    if (typeof targetEl.setAttribute === "function" && revId) {
      targetEl.setAttribute("data-reviewlens-id", revId);
    }

    // Prevent duplicate badges on re-renders or lazy-load observer updates
    const existingBadge =
      typeof targetEl.querySelector === "function"
        ? targetEl.querySelector('[data-reviewlens-badge="true"]')
        : null;
    if (existingBadge) {
      if (typeof existingBadge.remove === "function") existingBadge.remove();
    }

    if (typeof document.createElement === "function") {
      const badge = document.createElement("aside");
      badge.className = `reviewlens-inline-badge ${indicator.pageBadgeClass}`;
      badge.setAttribute("data-reviewlens-badge", "true");
      if (revId) badge.setAttribute("data-reviewlens-id", revId);
      badge.setAttribute("role", "note");
      badge.setAttribute("tabindex", "0");

      const confPct =
        res.confidence != null && !Number.isNaN(Number(res.confidence))
          ? `${Math.round(Number(res.confidence) * 100)}%`
          : "N/A";
      const topReason =
        Array.isArray(res.reasons) && res.reasons[0] && res.reasons[0].text
          ? String(res.reasons[0].text)
          : "Pattern indicator estimate (not proof).";

      badge.setAttribute(
        "aria-label",
        `${indicator.ariaLabel} (${confPct} estimate): ${topReason}`
      );

      const symbolSpan = document.createElement("span");
      symbolSpan.className = "reviewlens-inline-badge-symbol";
      symbolSpan.setAttribute("aria-hidden", "true");
      symbolSpan.textContent = indicator.icon;

      const titleSpan = document.createElement("span");
      titleSpan.className = "reviewlens-inline-badge-title";
      titleSpan.textContent = `ReviewLens: ${indicator.pageLabel} (${confPct} est.)`;

      const reasonSpan = document.createElement("span");
      reasonSpan.className = "reviewlens-inline-badge-reason";
      reasonSpan.textContent = topReason;

      badge.appendChild(symbolSpan);
      badge.appendChild(titleSpan);
      badge.appendChild(reasonSpan);

      if (typeof targetEl.prepend === "function") {
        targetEl.prepend(badge);
      } else if (targetEl.firstChild && typeof targetEl.insertBefore === "function") {
        targetEl.insertBefore(badge, targetEl.firstChild);
      } else if (typeof targetEl.appendChild === "function") {
        targetEl.appendChild(badge);
      }
    }
  }

  return { highlightedCount: matchedIds.length, matchedIds };
}

/**
 * Opt-in highlighting of suspicious reviews mapped by stable ID / DOM text verification.
 * Watches lazy-loaded DOM changes via a bounded MutationObserver and auto-cleans on SPA navigation.
 * @param {object} options
 */
function applyReviewHighlights(options = {}) {
  const results = Array.isArray(options.results) ? options.results : [];
  const rawReviews = Array.isArray(options.reviews) ? options.reviews : [];
  const expectedUrl = normalizePageUrlForHighlight(options.url || "");
  const currentUrl =
    typeof window !== "undefined" && window.location && window.location.href
      ? normalizePageUrlForHighlight(window.location.href)
      : "";

  if (expectedUrl && currentUrl && expectedUrl !== currentUrl) {
    clearReviewHighlights();
    return {
      success: false,
      error: "STALE_PAGE_CONTEXT",
      message: "Page changed before highlights could be applied.",
      highlightedCount: 0,
      matchedIds: [],
    };
  }

  clearReviewHighlights();
  if (results.length === 0) {
    return { success: true, highlightedCount: 0, matchedIds: [] };
  }

  ensureHighlightStylesheet();
  const { highlightedCount, matchedIds } = renderMatchedHighlights(results, rawReviews);

  highlightState.enabled = true;
  highlightState.expectedUrl = expectedUrl || currentUrl || null;
  highlightState.results = results;
  highlightState.reviews = rawReviews;
  highlightState.mutationCount = 0;

  // Bounded observer for lazy-loaded reviews + SPA URL change cleanup
  const maxWaitMs = Math.max(0, Math.min(60000, Number(options.observeMs ?? 30000)));
  const maxMutations = Math.max(1, Math.min(200, Number(options.maxMutations ?? 80)));
  const rootNode =
    typeof document !== "undefined" ? document.body || document.documentElement : null;

  const checkUrlOrCleanup = () => {
    const nowUrl =
      typeof window !== "undefined" && window.location && window.location.href
        ? normalizePageUrlForHighlight(window.location.href)
        : "";
    if (highlightState.expectedUrl && nowUrl && nowUrl !== highlightState.expectedUrl) {
      clearReviewHighlights();
      return true;
    }
    return false;
  };

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    highlightState.navHandler = () => {
      clearReviewHighlights();
    };
    window.addEventListener("popstate", highlightState.navHandler);
    window.addEventListener("hashchange", highlightState.navHandler);
  }

  if (maxWaitMs > 0 && typeof MutationObserver !== "undefined" && rootNode) {
    highlightState.observer = new MutationObserver((mutations) => {
      if (!highlightState.enabled || checkUrlOrCleanup()) return;

      // Ignore mutations caused solely by our own ReviewLens badges
      const hasExternalNodes = Array.isArray(mutations)
        ? mutations.some((m) =>
            Array.from(m.addedNodes || []).some(
              (n) => !n || !n.getAttribute || n.getAttribute("data-reviewlens-badge") !== "true"
            )
          )
        : true;
      if (!hasExternalNodes) return;

      highlightState.mutationCount += Array.isArray(mutations) ? mutations.length : 1;
      if (highlightState.mutationCount >= maxMutations) {
        if (highlightState.observer) {
          try {
            highlightState.observer.disconnect();
          } catch (_) {}
          highlightState.observer = null;
        }
        return;
      }

      if (highlightState.debounceTimer) clearTimeout(highlightState.debounceTimer);
      highlightState.debounceTimer = setTimeout(() => {
        if (!highlightState.enabled || checkUrlOrCleanup()) return;
        renderMatchedHighlights(highlightState.results, highlightState.reviews);
      }, 200);
    });

    try {
      highlightState.observer.observe(rootNode, { childList: true, subtree: true });
      highlightState.maxEndTimer = setTimeout(() => {
        if (highlightState.observer) {
          try {
            highlightState.observer.disconnect();
          } catch (_) {}
          highlightState.observer = null;
        }
      }, maxWaitMs);
    } catch (_) {
      // Ignore observer setup error on restricted roots
    }
  }

  return {
    success: true,
    highlightedCount,
    matchedIds,
  };
}

// Attach to window for executeScript in Chrome Extension MV3
if (typeof window !== "undefined") {
  window.extractReviews = extractReviews;
  window.extractReviewsWithObserver = extractReviewsWithObserver;
  window.SELECTORS = SELECTORS;
  window.extractSellerInfo = extractSellerInfo;
  window.extractAvailableTotalReviewCount = extractAvailableTotalReviewCount;
  window.extractIndicatorsFromContainer = extractIndicatorsFromContainer;
  window.applyReviewHighlights = applyReviewHighlights;
  window.clearReviewHighlights = clearReviewHighlights;
}

// Export for Node.js / Jest / test suites
if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    SELECTORS,
    extractReviews,
    extractReviewsWithObserver,
    extractSellerInfo,
    extractAvailableTotalReviewCount,
    extractIndicatorsFromContainer,
    extractAmazonReviews,
    extractFlipkartReviews,
    extractMeeshoReviews,
    extractFromGenericSelectors,
    extractFromPlatformSelectors,
    extractReviewBodyText,
    sanitizeReviewText,
    cleanText,
    parseRating,
    parseDate,
    isElementVisible,
    normalizeReviewId,
    extractFromSchema,
    extractFromSemanticAttributes,
    extractFromRepeatedSiblings,
    deduplicateAndFormat,
    applyReviewHighlights,
    clearReviewHighlights,
    findMatchingReviewDomElement,
    normalizePageUrlForHighlight,
    resolveSharedClassificationIndicator,
  };
}
