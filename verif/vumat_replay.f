c  Replay of a total-strain path (ccfcore order 11,22,33,12,13,23,
c  engineering shear) through the VUMAT ccf3d (ccf3d_vumat.f), one
c  material point, 31 SDVs, stepTime > 0 (no packaging call).
c  props.txt: 23 props, celent on the last line. path.txt: 6 strains
c  per row. out.txt: stress(6, ccfcore order), state(31) per row.
      program vreplay
      implicit real*8(a-h,o-z)
      character*80 cmname
      dimension props(23),density(1),coordMp(1,3),charLength(1),
     1 strainInc(1,6),relSpinInc(1,3),tempOld(1),stretchOld(1,6),
     2 defgradOld(1,9),fieldOld(1,1),stressOld(1,6),stateOld(1,31),
     3 enerInternOld(1),enerInelasOld(1),tempNew(1),stretchNew(1,6),
     4 defgradNew(1,9),fieldNew(1,1),stressNew(1,6),stateNew(1,31),
     5 enerInternNew(1),enerInelasNew(1),eps(6),ep(6)
      integer map(6), i, np, k
      data map /1,2,3,4,6,5/
      open(10, file='props.txt', status='old')
      read(10,*) np
      read(10,*) (props(i), i = 1, 23)
      read(10,*) charLength(1)
      close(10)
      density(1) = 1.d0
      enerInternOld(1) = 0.d0
      enerInelasOld(1) = 0.d0
      do i = 1, 6
        stressOld(1,i) = 0.d0
        ep(i) = 0.d0
      end do
      do i = 1, 31
        stateOld(1,i) = 0.d0
      end do
      dt = 1.d0
      stepTime = 1.d0
      totalTime = 1.d0
      open(11, file='path.txt', status='old')
      open(12, file='vout.txt', status='replace')
   10 read(11, *, end=20) (eps(i), i = 1, 6)
      do i = 1, 6
        fac = 1.d0
        if (i.gt.3) fac = 0.5d0
        strainInc(1,map(i)) = fac*(eps(i) - ep(i))
      end do
      call vumat(1, 3, 3, 31, 0, 23, 0, stepTime, totalTime, dt,
     1  cmname, coordMp, charLength, props, density, strainInc,
     2  relSpinInc, tempOld, stretchOld, defgradOld, fieldOld,
     3  stressOld, stateOld, enerInternOld, enerInelasOld,
     4  tempNew, stretchNew, defgradNew, fieldNew,
     5  stressNew, stateNew, enerInternNew, enerInelasNew)
      write(12,'(37es25.16e3)') (stressNew(1,map(i)), i = 1, 6),
     1 (stateNew(1,i), i = 1, 31)
      do i = 1, 6
        stressOld(1,i) = stressNew(1,i)
      end do
      do i = 1, 31
        stateOld(1,i) = stateNew(1,i)
      end do
c     the replayed strain is the VUMAT's own sum of increments
      do i = 1, 6
        ep(i) = stateNew(1,24+i)
      end do
      goto 10
   20 close(11)
      close(12)
      end
      subroutine xplb_exit
      stop 1
      end
