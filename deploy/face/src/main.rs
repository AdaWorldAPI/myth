//! Serves the face mirror: the page, the two wasm modules, the models and the
//! photographs of the face that mirrors. It receives nothing but requests for files; camera pictures and
//! readings stay in the visitor's browser, unless the page was opened with the key
//! of a responder, see `RESPONDER_URL`.
//!
//! `PORT` is the port (8080 without it), `SERVE_DIR` the folder (`/srv`).
//! `RESPONDER_URL` is a `wss://` address that computes the drawn face, see
//! `web/responder.js`; without it there is none and the page mirrors.
//! `RESPONDER_GUEST` is the key for whoever brings none, which everybody can read in the
//! page; without it the page only mirrors for them.

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::main]
async fn main() {
    let port = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);
    let dir = std::env::var("SERVE_DIR").unwrap_or_else(|_| "/srv".into());
    let missing = server::missing(dir.as_ref());
    assert!(missing.is_empty(), "missing in {dir}: {missing:?}");
    let address = std::net::SocketAddr::from(([0, 0, 0, 0], port));
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .unwrap_or_else(|e| panic!("bind {address}: {e}"));
    eprintln!("face page on {address}, serving {dir}");
    let responder = std::env::var("RESPONDER_URL").unwrap_or_default();
    let guest = std::env::var("RESPONDER_GUEST").unwrap_or_default();
    let site = server::app(dir.into(), &responder, &guest).unwrap_or_else(|e| panic!("{e}"));
    axum::serve(listener, site).await.expect("server");
}

#[cfg(not(target_arch = "wasm32"))]
mod server {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use axum::Router;
    use axum::extract::{Path as UrlPath, RawQuery, State};
    use axum::http::{HeaderName, HeaderValue, StatusCode, header};
    use axum::response::{Html, IntoResponse, Redirect, Response};
    use axum::routing::get;
    use tower_http::services::ServeDir;
    use tower_http::set_header::SetResponseHeaderLayer;

    /// Where `/` leads: the bundled models, and the head that measures how the
    /// person turns without being drawn.
    const START: &str = "/?models=/models&view=measure";
    const THEME: &str = "dark";
    const PAGE: &str = include_str!("../web/index.html");

    /// Without these the page cannot work.
    const NEEDED: [&str; 31] = [
        "chats.js",
        "ears.js",
        "ears-tap.js",
        "ears-worker.js",
        "own.js",
        "page.js",
        "responder.js",
        "picture.js",
        "voice.js",
        "worker.js",
        "pkg/face_landmarker_witness_bg.wasm",
        "panel/face_page_bg.wasm",
        "avatar/ict-light.mfa",
        "photos/list.json",
        "photos/brows.webp",
        "photos/cheeky.webp",
        "photos/close.webp",
        "photos/comfort.webp",
        "photos/expressions.webp",
        "photos/eyes.webp",
        "photos/lids.webp",
        "photos/lips.webp",
        "photos/mouth.webp",
        "photos/nod.webp",
        "photos/smile.webp",
        "photos/speech.webp",
        "photos/turn.webp",
        "photos/warm.webp",
        "models/face_detector.tflite",
        "models/face_landmarks_detector.tflite",
        "models/face_blendshapes.tflite",
    ];

    /// The needed files that are not in `dir` or that this server may not read.
    pub fn missing(dir: &Path) -> Vec<&'static str> {
        NEEDED
            .into_iter()
            .filter(|f| std::fs::File::open(dir.join(f)).is_err())
            .collect()
    }

    struct Site {
        page: String,
        dir: PathBuf,
    }

    /// Whether this can stand in the page and its policy as it is.
    fn plain_address(url: &str) -> bool {
        let rest = url
            .strip_prefix("wss://")
            .or(url.strip_prefix("ws://localhost:"));
        rest.is_some_and(|r| {
            !r.is_empty()
                && r.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-./:".contains(&b))
        })
    }

    /// The site, with the address of a responder or none.
    ///
    /// # Errors
    /// The address is no plain `wss://` one, or the key for everybody is none.
    pub fn app(dir: PathBuf, responder: &str, guest: &str) -> Result<Router, String> {
        if !responder.is_empty() && !plain_address(responder) {
            return Err("RESPONDER_URL is no plain wss:// address".into());
        }
        let in_a_key = |b: u8| b.is_ascii_alphanumeric() || b"-_".contains(&b);
        if !guest.is_empty() && !(guest.len() >= 24 && guest.bytes().all(in_a_key)) {
            return Err("RESPONDER_GUEST is no key".into());
        }
        let empty = face_page::Surface::default()
            .show(&[0.0; face_page::FIELDS.len()])
            .expect("the page's own frame");
        let page = PAGE
            .replace("{theme}", THEME)
            .replace("{surface}", &empty)
            .replace("{responder}", responder)
            .replace("{guest}", guest);
        // Camera and microphone are for this page alone, and nothing is fetched
        // from or sent to another host.
        let policy = format!(
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; \
             style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; \
             connect-src 'self' {responder}; \
             object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
        );
        let headers = [
            (header::CACHE_CONTROL, "no-cache"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
            (header::REFERRER_POLICY, "no-referrer"),
            (
                HeaderName::from_static("permissions-policy"),
                "camera=(self), microphone=(self), geolocation=()",
            ),
            (header::CONTENT_SECURITY_POLICY, policy.as_str()),
        ];
        let files = ServeDir::new(&dir).precompressed_gzip();
        let mut app = Router::new()
            .route("/", get(index))
            .route("/health", get(health))
            .route("/theme/{*path}", get(theme))
            .fallback_service(files)
            .with_state(Arc::new(Site { page, dir }));
        for (name, value) in headers {
            app = app.layer(SetResponseHeaderLayer::overriding(
                name,
                HeaderValue::from_str(value).map_err(|e| e.to_string())?,
            ));
        }
        Ok(app)
    }

    async fn index(State(site): State<Arc<Site>>, RawQuery(query): RawQuery) -> Response {
        // `view=head` is what the address said before the head was left undrawn.
        if query.is_none_or(|q| q.is_empty() || q.contains("view=head")) {
            return Redirect::temporary(START).into_response();
        }
        Html(site.page.clone()).into_response()
    }

    /// Healthy means that every file the page needs is there.
    async fn health(State(site): State<Arc<Site>>) -> Response {
        match missing(&site.dir) {
            m if m.is_empty() => "ok\n".into_response(),
            m => (StatusCode::SERVICE_UNAVAILABLE, format!("missing: {m:?}\n")).into_response(),
        }
    }

    async fn theme(UrlPath(path): UrlPath<String>) -> Response {
        match a2ui_theme::asset(&path) {
            Some(a) => ([(header::CONTENT_TYPE, a.media_type)], a.bytes).into_response(),
            None => StatusCode::NOT_FOUND.into_response(),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use axum::body::Body;
        use axum::http::Request;
        use tower::ServiceExt;

        fn folder(name: &str) -> PathBuf {
            let dir = std::env::temp_dir().join(format!("face_page_{name}_{}", std::process::id()));
            for f in NEEDED {
                let f = dir.join(f);
                std::fs::create_dir_all(f.parent().unwrap()).unwrap();
                std::fs::write(f, b"x").unwrap();
            }
            dir
        }

        async fn ask(app: &Router, uri: &str) -> Response {
            let request = Request::get(uri).body(Body::empty()).unwrap();
            app.clone().oneshot(request).await.unwrap()
        }

        async fn text(r: Response) -> String {
            let b = axum::body::to_bytes(r.into_body(), usize::MAX).await;
            String::from_utf8_lossy(&b.unwrap()).into_owned()
        }

        #[tokio::test]
        async fn the_root_leads_to_the_head_and_the_page_carries_the_surface() {
            let app = app(folder("root"), "", "").unwrap();
            for uri in ["/", "/?models=/models&view=head"] {
                let r = ask(&app, uri).await;
                assert_eq!(r.status(), StatusCode::TEMPORARY_REDIRECT);
                assert_eq!(r.headers()[header::LOCATION], START);
            }
            let page = text(ask(&app, START).await).await;
            assert!(page.contains("data-theme=\"dark\"") && page.contains("Mouth open"));
            assert!(!page.contains("{surface}") && !page.contains("{theme}"));
        }

        #[tokio::test]
        async fn only_what_is_there_is_served_and_only_to_this_page() {
            let app = app(folder("files"), "", "").unwrap();
            let r = ask(&app, "/pkg/face_landmarker_witness_bg.wasm").await;
            assert_eq!(r.headers()[header::CONTENT_TYPE], "application/wasm");
            let policy = r.headers()["permissions-policy"].to_str().unwrap();
            assert_eq!(policy, "camera=(self), microphone=(self), geolocation=()");
            for (uri, status) in [
                ("/theme/themes.css", StatusCode::OK),
                ("/theme/../Cargo.toml", StatusCode::NOT_FOUND),
                ("/%2e%2e/etc/passwd", StatusCode::NOT_FOUND),
                ("/nothing", StatusCode::NOT_FOUND),
            ] {
                assert_eq!(ask(&app, uri).await.status(), status, "{uri}");
            }
        }

        #[tokio::test]
        async fn a_responder_is_an_address_and_nothing_else() {
            let url = "wss://responder.example.org/face";
            let key = "a-key-that-everybody-has";
            let r = ask(&app(folder("responder"), url, key).unwrap(), START).await;
            let policy = r.headers()[header::CONTENT_SECURITY_POLICY]
                .to_str()
                .unwrap();
            assert!(policy.contains(&format!("connect-src 'self' {url};")));
            let page = text(r).await;
            assert!(page.contains(&format!("data-responder=\"{url}\" data-guest=\"{key}\"")));
            for bad in ["short", "a-key-with-a-\"quote\"-in-it"] {
                assert!(app(folder("bad"), url, bad).is_err(), "{bad}");
            }
            let r = ask(&app(folder("alone"), "", "").unwrap(), START).await;
            assert!(text(r).await.contains("data-responder=\"\""));
            for bad in [
                "https://x.example",
                "wss://",
                "wss://x' *",
                "wss://x\"><b>",
                "ws://x",
            ] {
                assert!(app(folder("bad"), bad, "").is_err(), "{bad}");
            }
        }

        #[tokio::test]
        async fn health_fails_when_a_model_is_gone() {
            let dir = folder("health");
            let app = app(dir.clone(), "", "").unwrap();
            assert_eq!(ask(&app, "/health").await.status(), StatusCode::OK);
            std::fs::remove_file(dir.join("models/face_blendshapes.tflite")).unwrap();
            let r = ask(&app, "/health").await;
            assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(text(r).await.contains("face_blendshapes"));
        }
    }
}
