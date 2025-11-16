from fastapi import Depends, status, Header
from utils.auth_helper import decode_token
from db.database import get_session
from sqlmodel import Session, select
from db.models import User, LoginSession
from utils.procedures import CustomError
import os

def get_current_user_dependency(authorization: str = Header(None), db: Session = Depends(get_session)):
    # 开发模式免登录：设置 DEV_ALLOW_ALL=true 即可生效
    if os.getenv('DEV_ALLOW_ALL') == 'true':
        user = db.exec(select(User)).first()
        if not user:
            # 自动创建一个默认用户
            user = User(name='Dev User', email='dev@local')
            db.add(user)
            db.commit()
            db.refresh(user)
        return user

    # 正常模式：要求 Authorization: Bearer <token>
    if not authorization or not authorization.lower().startswith('bearer '):
        raise CustomError(status_code=status.HTTP_401_UNAUTHORIZED, message='Invalid_Token')

    token = authorization.split(' ', 1)[1].strip()

    try:
        payload = decode_token(token)
        user_id = payload.get('user_id')

        u_query = select(User).where(User.id == user_id)
        user = db.exec(u_query).first()

        if not user:
            raise CustomError(status_code=status.HTTP_401_UNAUTHORIZED, message='Invalid_Token')

        session_id = payload.get('session_id')
        s_query = select(LoginSession).where(LoginSession.id == session_id)
        login_session = db.exec(s_query).first()

        if not login_session or login_session.is_logged_out is True:
            raise CustomError(status_code=status.HTTP_401_UNAUTHORIZED, message='Invalid_Token')

        if user.is_blocked is True:
            raise CustomError(status_code=status.HTTP_403_FORBIDDEN, message='You_Are_Blocked')

        return user

    except Exception:
        raise CustomError(status_code=status.HTTP_401_UNAUTHORIZED, message='Invalid_Token')
