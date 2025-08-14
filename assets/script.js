// Tiny clock badge (runs inside an iframe via components.html)
const root = document.getElementById("root");
function tick(){
  const d = new Date();
  root.innerHTML = `<div style="font-family:ui-sans-serif,system-ui; font-size:12px; opacity:.75;">
      ⏱️ ${d.toLocaleString()}
  </div>`;
}
tick();
setInterval(tick, 1000);
