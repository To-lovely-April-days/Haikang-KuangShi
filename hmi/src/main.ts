import { createApp } from "vue";
import { createRouter, createWebHashHistory } from "vue-router";
import App from "./App.vue";
import { start } from "./store";
import "./hmi.css";
import "./app.css";

import Start from "./pages/Start.vue";
import Control from "./pages/Control.vue";
import Samples from "./pages/Samples.vue";
import Adjust from "./pages/Adjust.vue";
import Camera from "./pages/Camera.vue";
import Advanced from "./pages/Advanced.vue";
import Blow from "./pages/Blow.vue";
import Fleet from "./pages/Fleet.vue";

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: "/", component: Start },
    { path: "/control", component: Control },
    { path: "/samples", component: Samples },
    { path: "/adjust", component: Adjust },
    { path: "/camera", component: Camera },
    { path: "/advanced", component: Advanced },
    { path: "/blow", component: Blow },
    { path: "/fleet", component: Fleet },
    { path: "/:rest(.*)*", redirect: "/" },
  ],
});

start();
createApp(App).use(router).mount("#app");
