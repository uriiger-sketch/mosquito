# App Store launch (iOS)

MosquitoNet is a web app. The App Store version is the same app inside a native
iOS shell ([Capacitor](https://capacitorjs.com), `native/`), with the listing
material in this folder. This page is the checklist: what is already done in the
repository, what only the account holder can do, and what to check on a real
iPhone before submitting.

**Status.** Everything that can be prepared without a Mac and an Apple Developer
account is in the repository and tested there. The Xcode project is compiled for
the simulator, unsigned, by CI (`.github/workflows/ios.yml`). **Nothing native has
been run on a device yet** — section 3 is not optional.

## 1. What is in the repository

| Piece | Where | Notes |
|---|---|---|
| Native shell | `native/` (`capacitor.config.json`, `ios/App/App.xcodeproj`) | Bundle ID `charity.mosquito.app`, iPhone + iPad, iOS 16+, Swift Package Manager (no CocoaPods). The app runs from its own bundle: no remote code, no service worker. |
| Build | `tools/build-native.sh` | Builds the same minified, CSP-protected site the web serves into `native/www`, writes version and build number into the Xcode project, runs `cap sync`. |
| Permissions | `native/ios/App/App/Info.plist` | Microphone and when-in-use location, each with its reason. No background modes, no tracking. `ITSAppUsesNonExemptEncryption = false`. |
| Privacy manifest | `native/ios/App/App/PrivacyInfo.xcprivacy` | Coarse location, device ID, usage data; not linked, not tracking. |
| Icon, launch screen | `native/ios/App/App/Assets.xcassets`, `tools/native-assets.js` | 1024 px, no alpha channel; drawn from `icon.svg`. |
| App behaviour in the shell | `NativeApp` in `index.html` | Location through the native plugin (one system prompt, in the app's name), screen kept on for station mode by the app, recovery steps that point to the iOS Settings app, no install instructions, no other platforms, no operator console. |
| Consent | Settings → **Share detections** | On by default after the introduction explains it; off stops all sharing. Guideline 5.1.1 asks for a way to withdraw consent. |
| Backend | `federated_server.py` (`_APP_ORIGINS`) | Accepts the shell's origin `capacitor://localhost` for writes, never for `/admin/*`. **Must be deployed before the app is submitted**, or the app shows "Offline" to the reviewer. |
| Privacy policy, support page | `privacy.html`, `support.html` | Served at `https://mosquito.charity/privacy.html` and `/support.html` once deployed; linked from the app (About, at the bottom). |
| Listing text | `appstore/metadata/` | Name, subtitle, keywords, description, promotional text, URLs, categories, review notes — in the layout `fastlane deliver` reads, or paste them by hand. Length limits are tested (`tests/appstore.test.js`). |
| App Privacy answers, age rating, export compliance | `appstore/privacy-labels.md` | |
| Screenshots | `appstore/screenshots/en-US/`, `tools/store-screenshots.js` | iPhone 6.9" (1320 × 2868) and iPad 13" (2064 × 2752), taken from the real app. |

## 2. What only you can do

1. **Apple Developer Program** membership (paid, yearly). An individual account
   shows your own name as the seller; an organisation account needs a D-U-N-S
   number and shows the organisation's name. Decide which before enrolling: it
   is tedious to change.
2. **Register the bundle ID** `charity.mosquito.app` (Certificates, Identifiers &
   Profiles) and **create the app** in App Store Connect with the name
   "MosquitoNet". If the name or the ID is taken or you prefer another, change
   `appId` in `native/capacitor.config.json` and `PRODUCT_BUNDLE_IDENTIFIER`
   (twice) in `native/ios/App/App.xcodeproj/project.pbxproj`; a test keeps the
   two equal.
3. **A contact address.** `support.html` and `privacy.html` send people to the
   project's public issue tracker, because the repository holds no e-mail
   address of yours and none should be invented. Apple wants a support page
   with a way to reach you, and a privacy policy that says who is responsible:
   add an address you are willing to publish (a mailbox at mosquito.charity
   would do) and the name of the person or organisation operating the service
   to both pages. App Review's own contact details (name, phone, e-mail) are
   entered privately in App Store Connect and are not published.
4. **Copyright line** for the listing (for example "2026 Your Name").
5. **Deploy first.** Merge this work to `main` so the website and the backend
   carry `privacy.html`, `support.html` and the new origin rule, and check that
   `https://mosquito.charity/privacy.html` opens.
6. **A Mac** with a current Xcode, Node 24 or later, and your Apple ID signed in
   to Xcode.

## 3. Build, test on a device, upload

```bash
git clone … && cd mosquito
npm ci                         # the site's minifiers
(cd native && npm ci)          # Capacitor (Node 24+)
BUILD=1 tools/build-native.sh  # every upload needs a higher BUILD
open native/ios/App/App.xcodeproj
```

In Xcode: target **App** → Signing & Capabilities → choose your Team (automatic
signing). Run on an iPhone, and on an iPad if you ship for iPad.

The version the app shows and reports is `X.Y.<BUILD>` (for example 3.10.1), as
on the web, where the last part is the deploy number. Commit the two version
lines the script changes in `project.pbxproj` when you upload a build.

**Check on the device** — none of this could be run in CI:

- [ ] First launch: the introduction, then one microphone prompt with the
      app's own explanation. No second prompt from the web view.
- [ ] One location prompt, in the name of MosquitoNet (not "localhost"), with
      the explanation from Info.plist. Refusing it leaves the app working.
- [ ] A detection: play the test sound (below) near the phone; the dial shows
      "Mosquito detected" and History lists it.
- [ ] **The map's background loads.** OpenStreetMap's tile servers refuse
      requests they cannot attribute; the shell sends an identifying
      User-Agent (`appendUserAgent` in `capacitor.config.json`) because a web
      view on `capacitor://localhost` sends no Referer. If the background stays
      empty, see "Map tiles" in section 5.
- [ ] Station mode: the screen stays on, dimmed, beyond the phone's auto-lock
      time; after ending the station the phone locks by itself again.
- [ ] Microphone refused in Settings → the app's sheet explains how to turn it
      back on, and "Try again" works afterwards.
- [ ] Leaving the app and coming back, a phone call, Siri: listening stops and
      resumes sensibly, and the app says so.
- [ ] Airplane mode: the app opens, listens and detects; a detection made
      offline is sent once the network is back.
- [ ] Settings → Share detections off: no request to `/detection` (Safari →
      Develop → the device → Web Inspector → Network), and the heartbeat's body
      is `{}`.
- [ ] About → Privacy policy and Support open and their back link returns to
      the app; the GBIF and OpenStreetMap links open in Safari.
- [ ] Nothing sits under the Dynamic Island or the home indicator; landscape
      and, on iPad, Split View and Slide Over look right.
- [ ] Starting to listen while music plays: note what happens to the music
      (iOS decides; mention it in the support page if it surprises).
- [ ] Quit and reopen: history and settings are still there.

**Test sound for you and for App Review.** `node tests/e2e/make-wav.js /tmp/mn`
writes the synthetic recordings the automated tests use; `mosquito-464.wav` is a
mosquito at 464 Hz. Played into the microphone *as a file* it is detected in
every test run. Played through a loudspeaker into a real phone it has not been
tried: do that once. If it works, attach the file to the review notes in App
Store Connect (App Review Information → Attachment). If it does not, record a
short video of the app detecting a real mosquito or the played sound and attach
that instead — a reviewer who cannot see the main feature work rejects under
guideline 2.1.

**Upload.** Product → Archive, then Distribute App → App Store Connect. Try the
build with TestFlight (internal testing needs no review) before submitting it.

## 4. App Store Connect, field by field

| Field | Value |
|---|---|
| Name, subtitle, promotional text, description, keywords | `metadata/en-US/*.txt` |
| Support URL, marketing URL, privacy policy URL | `metadata/en-US/*_url.txt` |
| Primary / secondary category | Utilities / Education (`metadata/*_category.txt`). Not *Medical*: the app is not a medical app, and that category is reviewed as one. |
| Screenshots | `screenshots/en-US/` — the 6.9" iPhone set and the 13" iPad set cover every smaller size. |
| App Privacy | `privacy-labels.md` |
| Age rating, export compliance, content rights, medical device, EU trader status | `privacy-labels.md`, "Other questionnaires" |
| App Review notes | `metadata/review_information/notes.txt` — plus your contact details and the test sound or video. Sign-in required: No. |
| Price | Free, all territories (or only those you choose). No in-app purchases. |
| Release notes | `metadata/en-US/release_notes.txt` |

## 5. What App Review may object to

In rough order of likelihood, with what is already in place.

1. **"This is a website in a wrapper" (4.2, minimum functionality).** In place:
   everything is bundled and works offline, nothing is loaded from the web, the
   app uses the microphone and location through native permission flows and
   keeps the screen on natively, and it shows nothing that says "browser",
   "install" or another platform. If it is still raised, the usual answer is a
   native feature a website cannot offer; the next candidates would be a
   detection notification while the screen is dimmed and a Home Screen widget
   with last night's count.
2. **The reviewer cannot make it detect anything (2.1).** The test sound or a
   demo video, above.
3. **Health claims (1.4.1).** The listing and the app say what the app cannot
   do, never name a species as fact, and make no claim to prevent disease. Keep
   that discipline in every later edit of the description — "protects you
   from malaria" would be a rejection, and untrue.
4. **Data and consent (5.1.1, 5.1.2).** What is shared is explained before
   listening starts; one switch turns it off; the policy is linked in the app
   and in the listing; the privacy answers match the code.
5. **Permission texts (5.1.1).** Both say what the data is used for and that
   location is optional. Do not shorten them to "needed for the app to work".
6. **Map tiles.** OpenStreetMap's public tile servers are run by volunteers for
   light use and may block an app that becomes popular; their policy asks apps
   to identify themselves (done) and to move to another source when traffic
   grows. If the background does not load on the device, or the app takes off,
   switch the tile URL (`L.tileLayer` in `index.html`, `img-src` in
   `tools/csp-meta.js` and the server's CSP) to a provider with an account —
   a decision with a running cost, so it is yours.
7. **"Charity" in the domain.** The app asks for no money. Do not add a
   donation link without reading guideline 3.2.1: only approved nonprofits may
   collect donations inside an app; others may only link out to Safari.

## 6. Afterwards

- **Updates.** A change to the web app reaches App Store users only through a
  new build and a new review. Raise `BUILD`, run `tools/build-native.sh`,
  archive, upload, submit with release notes.
- **Server compatibility.** App Store users update slowly. Keep the backend
  accepting what older app versions send, as it does for older web versions.
- **Dependencies.** `native/package.json` pins Capacitor and the geolocation
  plugin exactly. Bump them deliberately (new iOS releases need it about once a
  year), rerun `npx cap sync ios`, and let the iOS workflow compile the result.
- **Android.** Not prepared. The same `native/` project can gain an Android app
  (`npx cap add android`); Google Play needs its own listing, data-safety form
  and testing.
