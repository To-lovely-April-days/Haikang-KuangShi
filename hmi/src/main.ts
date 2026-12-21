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
import Boxes from "./pages/Boxes.vue";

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
    { path: "/boxes", component: Boxes },
    // 总控里进入某个盒子：界面由 App.vue 整屏内嵌那个盒子自己的界面，这里只占个路由
    { path: "/box/:id(\\d+)", component: { render: () => null } },
    { path: "/:rest(.*)*", redirect: "/" },
  ],
});

start();
createApp(App).use(router).mount("#app");
