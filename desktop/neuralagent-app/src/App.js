import React, { useEffect, useCallback, useState } from 'react';
import './App.css';
import {
  HashRouter as Router, // BrowserRouter
  Routes,
  Route
} from "react-router-dom";
import { useSelector, useDispatch } from 'react-redux';
import LoadingDialog from './components/LoadingDialog';
import FullLoading from './components/FullLoading';
import constants from './utils/constants';
import MessageBar from './components/Elements/MessageBar';
import { setAppLoading, setUser, setAccessToken, setLoadingDialog } from './store';
import RedirectTo from './components/RedirectTo';
import axios from './utils/axios';
import { refreshToken } from './utils/helpers';
import { AppMainContainer, OverlayContainer } from './layouts/Containers';
import Sidebar from './layouts/Sidebar';
import { useLocation } from 'react-router-dom';

import Login from './views/Login';
import SignUp from './views/SignUp';
import Home from './views/Home';
import Thread from './views/Thread';
import Overlay from './views/Overlay';
import BackgroundAuth from './views/BackgroundAuth';
import BackgroundTask from './views/BackgroundTask';
import BackgroundSetup from './views/BackgroundSetup';

function AppRoutes() {
  const location = useLocation();
  const isOverlayRoute = location.pathname === '/overlay';
  const isBackgroundModeRoutes = location.pathname === '/background-auth' || location.pathname === '/background-task' || location.pathname === '/background-setup';

  const accessToken = useSelector(state => state.accessToken);
  const isError = useSelector(state => state.isError);
  const errorMessage = useSelector(state => state.errorMessage);
  const isSuccess = useSelector(state => state.isSuccess);
  const successMsg = useSelector(state => state.successMsg);

  return (
    <>
      {isError && <MessageBar message={errorMessage} backgroundColor='var(--danger-color)' />}
      {isSuccess && <MessageBar message={successMsg} backgroundColor='var(--success-color)' />}

      {accessToken !== null ? (
        isOverlayRoute || isBackgroundModeRoutes ? (
          isOverlayRoute ? (
            <OverlayContainer>
              <Routes>
                <Route path="/overlay" element={<Overlay />} />
              </Routes>
            </OverlayContainer>
          ) : (
            <Routes>
              <Route path="/background-auth" element={<BackgroundAuth />} />
              <Route path="/background-task" element={<BackgroundTask />} />
              <Route path="/background-setup" element={<BackgroundSetup />} />
            </Routes>
          )
        ) : (
          <AppMainContainer>
            <Sidebar />
            <Routes>
              <Route path='/' element={<Home />} />
              <Route path='/threads/:tid' element={<Thread />} />
              <Route path="*" element={<RedirectTo linkType="router" to="/" redirectType="replace" />} />
            </Routes>
          </AppMainContainer>
        )
      ) : (
        <Routes>
          <Route path="login" element={<Login />} />
          <Route path="signup" element={<SignUp />} />
          <Route path="*" element={<RedirectTo linkType="router" to="/login" redirectType="replace" />} />
        </Routes>
      )}
    </>
  );
}


function App() {

  const isAppLoading = useSelector(state => state.isAppLoading);
  const isFullLoading = useSelector(state => state.isFullLoading);
  const isLoadingDialog = useSelector(state => state.isLoadingDialog);

  const dispatch = useDispatch();
  const [windowDims, setWindowDims] = useState({
    height: window.innerHeight,
    width: window.innerWidth
  });
  const handleResize = () => {
    setWindowDims({
      height: window.innerHeight,
      width: window.innerWidth
    });
  }

  useEffect(() => {
    window.addEventListener('resize', handleResize);

    return () => {
        window.removeEventListener('resize', handleResize);
    };
  }, []);

  // 把 getUserInfo 的定义放在使用它的 useEffect 之前
  const getUserInfo = useCallback((accessToken) => {
    dispatch(setAppLoading(true));
    axios.get('/auth/user_info', {
      headers: {
        'Authorization': 'Bearer ' + accessToken,
      }
    }).then((response) => {
      dispatch(setUser(response.data));
      dispatch(setAppLoading(false));
    }).catch((error) => {
      if (error.response.status === constants.status.UNAUTHORIZED) {
        refreshToken();
      } else {
        dispatch(setAppLoading(false));
      }
    });
  }, [dispatch]);

  // 仅保留一个 useEffect（定义在 getUserInfo 之后），删除前面重复的那一个
  useEffect(() => {
    const asyncTask = async () => {
      const storedAccessToken = await window.electronAPI.getToken();
      console.log(storedAccessToken);
      if (storedAccessToken !== undefined && storedAccessToken !== null) {
        dispatch(setAccessToken(storedAccessToken));
        getUserInfo(storedAccessToken);
      } else {
        dispatch(setAppLoading(false));
      }
    };
    asyncTask();
  }, [dispatch, getUserInfo]);

  const cancelAllRunningTasks = useCallback(async () => {
    const token = await window.electronAPI.getToken();
    if (token === null) {
      return;
    }
    dispatch(setLoadingDialog(true));
    try {
      await axios.post(`/threads/cancel_all_running_tasks`, {}, {
        headers: {
          'Authorization': `Bearer ${token}`,
        },
      });
      window.electronAPI.stopAIAgent();
    } catch (error) {
    } finally {
      dispatch(setLoadingDialog(false));
    }
  }, [dispatch]);

  useEffect(() => {
    if (window.electronAPI?.onCancelAllTasksTrigger) {
      window.electronAPI.onCancelAllTasksTrigger(async () => {
        await cancelAllRunningTasks();
        window.electronAPI.cancelAllTasksDone();
      });
    }
  }, [cancelAllRunningTasks]);

  return (
    <>
      {
        isFullLoading ? <FullLoading /> : <></>
      }
      {
        isLoadingDialog ? <LoadingDialog /> : <></>
      }
      {
        isAppLoading ? <FullLoading /> :
        <Router>
          <AppRoutes />
        </Router>
      }
    </>
  );
}


export default App;