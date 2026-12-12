import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, auth, type User } from "./api";
import Chat from "./Chat";
import Search from "./Search";
import Admin from "./Admin";
import "./styles.css";

const DEMO = [
  ["evan@northwind.example", "Evan", "new hire · everyone"],
  ["alice@northwind.example", "Alice", "engineering"],
  ["harry@northwind.example", "Harry", "hr"],
  ["lena@northwind.example", "Lena", "VP · all groups · admin"],
];

function Login({ onLogin }: { onLogin: (u: User) => void }) {
  const [email, setEmail] = useState(DEMO[0][0]);
  const [password, setPassword] = useState("atlas-demo");
  const [err, setErr] = useState("");
  const submit = async (e?: React.FormEvent, as?: string) => {
    e?.preventDefault();
    try {
      const r = await api<{ access_token: string; user: User }>("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ email: as ?? email, password }),
      });
      auth.set(r.access_token);
      onLogin(r.user);
    } catch (x) {
      setErr(String((x as Error).message));
    }
  };
  return (
    <div className="login">
      <form onSubmit={submit} className="card">
        <h1>Atlas</h1>
        <p className="muted">Permission-aware knowledge copilot for Northwind Robotics</p>
        <input value={email} onChange={(e) => setEmail(e.target.value)} placeholder="email" />
        <input value={password} type="password" onChange={(e) => setPassword(e.target.value)} />
        <button type="submit">Sign in</button>
        {err && <p className="error">{err}</p>}
        <p className="muted small">Demo users: same question, different permissions:</p>
        <div className="demo-users">
          {DEMO.map(([e, n, g]) => (
            <button type="button" key={e} className="ghost" onClick={() => submit(undefined, e)}>
              <b>{n}</b>
              <span>{g}</span>
            </button>
          ))}
        </div>
      </form>
    </div>
  );
}

function App() {
  const [user, setUser] = useState<User | null>(null);
  const [tab, setTab] = useState<"chat" | "search" | "admin">("chat");
  useEffect(() => {
    if (auth.token) api<User>("/api/auth/me").then(setUser).catch(() => auth.set(null));
  }, []);
  if (!user) return <Login onLogin={setUser} />;
  return (
    <div className="app">
      <header>
        <span className="logo">◆ Atlas</span>
        <nav>
          <button className={tab === "chat" ? "active" : ""} onClick={() => setTab("chat")}>Ask</button>
          <button className={tab === "search" ? "active" : ""} onClick={() => setTab("search")}>Search</button>
          {user.is_admin && (
            <button className={tab === "admin" ? "active" : ""} onClick={() => setTab("admin")}>Admin</button>
          )}
        </nav>
        <span className="who">
          {user.name} <span className="muted">[{user.groups.join(", ")}]</span>
          <button className="ghost" onClick={() => { auth.set(null); location.reload(); }}>Sign out</button>
        </span>
      </header>
      <main>{tab === "chat" ? <Chat /> : tab === "search" ? <Search /> : <Admin />}</main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
