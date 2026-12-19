import { Container } from "@cloudflare/containers";

export class AegisContainer extends Container {
  defaultPort = 8000;
  sleepAfter = "5m";
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/" || url.pathname === "/index.html") {
      return env.ASSETS.fetch(request);
    }
    const norm = (s) => (s || "").replace(/\s+/g, "").toLowerCase();
    if (env.DEMO_PASSCODE && norm(request.headers.get("X-Demo-Passcode")) !== norm(env.DEMO_PASSCODE)) {
      return Response.json({ detail: "Invalid or missing demo passcode." }, { status: 401 });
    }
    const container = env.AEGIS_CONTAINER.getByName("aegis-singleton");
    if (url.pathname === "/wake") {
      return container.fetch(new Request(new URL("/health", url.origin), { method: "GET" }));
    }
    return container.fetch(request);
  },
};

