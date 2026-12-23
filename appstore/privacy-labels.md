# App Privacy answers (App Store Connect → App Privacy)

These are the answers that match what the app does (`index.html`: `reportDetection`,
`statsContext`, the heartbeat; `federated_server.py`: what is stored) and the privacy
manifest in the Xcode project (`native/ios/App/App/PrivacyInfo.xcprivacy`). If the
app starts to send anything else, change all three together, and `privacy.html`.

**Do you or your third-party partners collect data from this app?** Yes.

| Data type (Apple's name) | Collected | Linked to the user | Used for tracking | Purposes |
|---|---|---|---|---|
| Location → **Coarse Location** | Yes | No | No | App Functionality, Analytics |
| Identifiers → **Device ID** | Yes | No | No | App Functionality |
| Usage Data → **Other Usage Data** | Yes | No | No | App Functionality, Analytics |

Everything else: **not collected** — in particular Precise Location, Audio Data,
Contact Info, Health & Fitness, User Content, Browsing/Search History, Purchases,
Diagnostics, Advertising Data and Sensitive Info.

Why each answer:

- **Coarse Location.** A shared detection carries the position rounded to a ~2 km grid
  and shifted by up to ~1.5 km on the device (or, with location off, only the country of
  the time zone). The exact position never leaves the device, so *Precise Location* is
  not collected.
- **Device ID.** A random ID the app generates, sent with a detection and the heartbeat
  and stored by the server only as a hash, for 30 days. It is not the IDFA or IDFV.
  Apple's definition of Device ID includes app-generated device-level IDs, so it is
  declared.
- **Other Usage Data.** The detection itself (that a mosquito was heard, wingbeat
  frequency, confidence, time), the heartbeat while the app is open, and the coarse
  device context sent with a detection (operating system, phone/tablet, sensitivity
  setting, sample rate, UTC offset, assumed room temperature, app version).
- **Not linked.** There is no account and no name, e-mail address or other identity:
  the data cannot be tied to a person. The ID↔detection link is deleted after 30 days.
- **Audio Data: not collected.** Sound is analysed on the device and discarded; no
  audio and nothing derived from speech is stored or sent.
- **Tracking: none.** No data is combined with third-party data or shared with
  advertisers or data brokers; no `NSUserTrackingUsageDescription`, no ATT prompt.
- **Third parties.** OpenStreetMap's tile servers receive ordinary web requests for map
  images (IP address, which tiles). That is not a data collection *by the app or its
  partners* in Apple's sense (no SDK, nothing sent beyond the image request), and it is
  disclosed in `privacy.html`.

Optional disclosure: the questionnaire asks whether collection is optional. It is
(Settings → Share detections; location can be refused), but data collected for *App
Functionality* must still be declared, so the table above stays as it is.

## Other questionnaires

- **Age rating:** answer "None" to every content question. Medical/Treatment
  Information: **None** (the app gives no medical or treatment information beyond
  general advice; if App Review disagrees, "Infrequent/Mild" still gives 4+ in most
  regions). Unrestricted web access: **No**. User-generated content, messaging,
  advertising: **No**. Result: 4+.
- **Export compliance:** the app uses only the system's HTTPS (exempt). Info.plist
  already declares `ITSAppUsesNonExemptEncryption = false`, so no question is asked per
  build.
- **Content rights:** "contains third-party content" → Yes; you have the rights: the
  map records are from GBIF-mediated datasets (CC0 / CC BY, credited per record in the
  app), VectorNet (ECDC/EFSA) and published surveillance; the map background is ©
  OpenStreetMap contributors (ODbL), credited on the map.
- **Regulated medical device:** No.
- **Digital Services Act (EU):** you must declare trader / non-trader status. A free
  app with no revenue published by an individual is normally "non-trader"; decide this
  yourself, it is a legal statement.
- **Price:** Free. No in-app purchases.
